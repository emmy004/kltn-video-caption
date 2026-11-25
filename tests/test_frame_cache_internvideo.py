"""Đối chiếu frame trước/sau cache và vòng đời bộ đọc, không cần tải model."""
import ast
import json
import gc
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch

NOTEBOOK=Path(__file__).resolve().parents[1]/'colab/Xu_ly_video_tren_Kaggle.ipynb'


def classes():
    nb=json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    nodes=[x for c in nb['cells'] if c['cell_type']=='code' for x in ast.parse(''.join(c['source'])).body]
    reader=next(x for x in nodes if isinstance(x,ast.ClassDef) and x.name=='DocKhungHinhVideo')
    model=next(x for x in nodes if isinstance(x,ast.ClassDef) and x.name=='MoHinhInternVideo2')
    methods=[x for x in model.body if isinstance(x,ast.FunctionDef) and x.name in {'doc_video','trich_8_khung_hinh','mo_ta_doan','mo_ta_nhom','_sinh_mo_ta_nhom','_thu_batch_va_giam_khi_oom'}]
    wrapper=ast.ClassDef(name='Engine',bases=[],keywords=[],body=methods,decorator_list=[])
    tree=ast.fix_missing_locations(ast.Module(body=[reader,wrapper],type_ignores=[]))
    ns={'cv2':cv2,'np':np,'Image':Image,'torch':torch,'time':time,'gc':gc,'INTERNVIDEO_MAX_TOKENS':256,'chuan_hoa':lambda s:' '.join(s.split())}
    exec(compile(tree,'frame_cache','exec'),ns)
    return ns['DocKhungHinhVideo'],ns['Engine']


def transform(image):
    return torch.from_numpy(np.asarray(image).copy()).permute(2,0,1).float()/255


def reference(path,start,end):
    """Cách lấy frame trước tối ưu: mở lại và seek từng mốc."""
    cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS) or 30
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));duration=total/fps
    a=max(0,min(start,max(0,duration-.1)))
    b=max(a+.05,min(end,max(.05,duration-1e-3)))
    images=[]
    try:
        for t in np.linspace(a,b,8):
            cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,min(total-1,int(t*fps))))
            ok,frame=cap.read()
            if ok:images.append(transform(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))))
    finally:cap.release()
    return torch.stack(images)


class FrameCacheTest(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.path=Path(self.temp.name)/'sample.avi'
        writer=cv2.VideoWriter(str(self.path),cv2.VideoWriter_fourcc(*'MJPG'),10,(32,32))
        if not writer.isOpened():self.skipTest('MJPG writer unavailable')
        for i in range(100):writer.write(np.full((32,32,3),i*2,dtype=np.uint8))
        writer.release()
        self.Reader,Engine=classes();self.engine=Engine()
        self.blurs=[]
        def blur(frame):self.blurs.append(1);return frame
        self.engine._lam_mo_mat=blur;self.engine.transform=transform

    def tearDown(self):self.temp.cleanup()

    def test_adjacent_segments_keep_identical_tensors_and_reuse_boundary(self):
        expected=[reference(self.path,a,b) for a,b in [(0,1),(1,1.9)]]
        with patch.object(cv2,'VideoCapture',wraps=cv2.VideoCapture) as opens:
            with self.engine.doc_video(self.path) as reader:
                actual=[self.engine.trich_8_khung_hinh(self.path,a,b,bo_doc=reader) for a,b in [(0,1),(1,1.9)]]
                self.assertEqual(reader.so_frame_doc,15)
                self.assertEqual(reader.so_frame_dung_lai,1)
                self.assertEqual(len(self.blurs),15)
            self.assertEqual(opens.call_count,1)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(actual,expected)))
        self.assertFalse(reader.cap.isOpened());self.assertFalse(reader.bo_nho)

    def test_repeated_frame_is_prepared_once_and_cache_stays_bounded(self):
        with self.engine.doc_video(self.path) as reader:
            tensor=self.engine.trich_8_khung_hinh(self.path,0,.05,bo_doc=reader)
            self.assertEqual(tuple(tensor.shape),(8,3,32,32))
            self.assertEqual(reader.so_frame_doc,1)
            self.assertEqual(reader.so_frame_dung_lai,7)
            for i in range(11):self.engine.trich_8_khung_hinh(self.path,i*0.8,i*0.8+.7,bo_doc=reader)
            self.assertLessEqual(len(reader.bo_nho),64)
            self.assertTrue(all(x.device.type=='cpu' for x in reader.bo_nho.values()))

    def test_reader_releases_on_error_and_new_video_has_no_old_cache(self):
        with self.assertRaisesRegex(RuntimeError,'cancel'):
            with self.engine.doc_video(self.path) as reader:
                self.engine.trich_8_khung_hinh(self.path,0,1,bo_doc=reader)
                raise RuntimeError('cancel')
        self.assertFalse(reader.cap.isOpened());self.assertFalse(reader.bo_nho)
        with self.engine.doc_video(self.path) as fresh:
            self.assertEqual(fresh.so_frame_dung_lai,0);self.assertFalse(fresh.bo_nho)

    def test_generation_settings_unchanged_and_metrics_split(self):
        calls=[]
        def generate_caption(**kw):calls.append(kw);return torch.tensor([[4]])
        def build_input_ids(*a,**kw):
            return {"input_ids":torch.tensor([0]),"attention_mask":torch.tensor([1]),"index":torch.tensor([True])}
        self.engine.model=SimpleNamespace(generate_caption=generate_caption,build_input_ids=build_input_ids,lm=SimpleNamespace(config=SimpleNamespace(model_type="mistral"),generation_config=SimpleNamespace(use_cache=True)))
        self.engine.tokenizer=SimpleNamespace(encode=lambda s,**kw:s.split(),batch_decode=lambda *a,**k:['A person prepares food.'])
        self.engine.prompt='Describe 1-3 sentences';self.engine.thiet_bi='cpu'
        with self.engine.doc_video(self.path) as reader:
            desc=self.engine.mo_ta_doan(self.path,0,1,bo_doc=reader)
        self.assertEqual(desc,'A person prepares food.')
        self.assertEqual(calls[0]['num_beams'],1)
        self.assertEqual(calls[0]['max_new_tokens'],256)
        self.assertFalse(calls[0]['do_sample'])
        self.assertEqual(tuple(calls[0]['video'].shape),(1,8,3,32,32))
        self.assertEqual(calls[0]['video'].dtype,torch.float16)
        report=self.engine.do_nhom_cuoi
        self.assertGreaterEqual(report['giay_doc_khung_hinh'],0)
        for key in ['giay_chuyen_tensor','giay_suy_luan']:self.assertGreaterEqual(report['cac_luot'][0][key],0)
        self.assertEqual(report['so_frame_doc'],8)
        self.assertEqual(report['cac_luot'][0]['so_token_van_ban_tra_ve'],[4])
        self.assertIs(report['cac_luot'][0]['kv_cache_cau_hinh'],True)

    def test_batch_four_preserves_shapes_and_order(self):
        calls=[]
        def generate_caption(**kw):
            calls.append(kw)
            b=kw['video'].shape[0]
            return torch.arange(b).unsqueeze(1)
        def build_input_ids(*a,**kw):
            return {"input_ids":torch.tensor([1,0,2]),"attention_mask":torch.tensor([1,1,1]),"index":torch.tensor([False,True,False])}
        self.engine.model=SimpleNamespace(
            generate_caption=generate_caption,
            build_input_ids=build_input_ids,
            lm=SimpleNamespace(config=SimpleNamespace(model_type="mistral"),generation_config=SimpleNamespace(use_cache=True)),
        )
        self.engine.tokenizer=SimpleNamespace(
            encode=lambda s,**kw:s.split(),
            batch_decode=lambda out,**k:[f"Clip {int(row[0])}." for row in out],
        )
        self.engine.prompt='Describe 1-3 sentences';self.engine.thiet_bi='cpu'
        segments=[(0,1),(1,2),(2,3),(3,4)]
        with self.engine.doc_video(self.path) as reader:
            out=self.engine.mo_ta_nhom(self.path,segments,bo_doc=reader)
        self.assertEqual(out,['Clip 0.','Clip 1.','Clip 2.','Clip 3.'])
        self.assertEqual(len(calls),1)
        self.assertEqual(tuple(calls[0]['video'].shape),(4,8,3,32,32))
        self.assertEqual(tuple(calls[0]['input_ids'].shape),(4,3))
        self.assertEqual(tuple(calls[0]['attention_mask'].shape),(4,3))
        self.assertEqual(tuple(calls[0]['video_idx'].shape),(4,3))
        self.assertEqual(self.engine.do_nhom_cuoi['so_doan_yeu_cau'],4)
        self.assertEqual(self.engine.do_nhom_cuoi['cac_luot'][0]['trang_thai'],'hoan_thanh')

    def test_oom_splits_batch_four_down_to_one_and_keeps_order(self):
        tried=[]
        def generate_caption(**kw):
            b=kw['video'].shape[0]
            tried.append(b)
            # Giả lập batch 4 OOM toàn phần và batch 2 đầu OOM để kiểm tra nhánh 4 -> 2 -> 1 -> 1 và 2.
            if b==4 or (b==2 and len(tried)==2):
                raise torch.cuda.OutOfMemoryError('CUDA out of memory')
            first_pixel=kw['video'][:,0,0,0,0]
            return first_pixel.unsqueeze(1)
        def build_input_ids(*a,**kw):
            return {"input_ids":torch.tensor([1,0,2]),"attention_mask":torch.tensor([1,1,1]),"index":torch.tensor([False,True,False])}
        self.engine.model=SimpleNamespace(
            generate_caption=generate_caption,
            build_input_ids=build_input_ids,
            lm=SimpleNamespace(config=SimpleNamespace(model_type="mistral"),generation_config=SimpleNamespace(use_cache=True)),
        )
        self.engine.tokenizer=SimpleNamespace(
            encode=lambda s,**kw:s.split(),
            batch_decode=lambda out,**k:[f"Val {float(row[0]):.3f}." for row in out],
        )
        self.engine.prompt='Describe 1-3 sentences';self.engine.thiet_bi='cpu'
        tensors=[torch.full((8,3,32,32),float(i),dtype=torch.float32) for i in range(4)]
        with patch.object(self.engine,'trich_8_khung_hinh',side_effect=tensors):
            out=self.engine.mo_ta_nhom(self.path,[(0,1),(1,2),(2,3),(3,4)])
        self.assertEqual(tried,[4,2,1,1,2])
        self.assertEqual(out,['Val 0.000.','Val 1.000.','Val 2.000.','Val 3.000.'])
        statuses=[x['trang_thai'] for x in self.engine.do_nhom_cuoi['cac_luot']]
        self.assertEqual(statuses,['het_vram','het_vram','hoan_thanh','hoan_thanh','hoan_thanh'])

    def test_oom_splits_batch_eight_to_four_and_preserves_order(self):
        tried=[]
        def generate_caption(**kw):
            b=kw['video'].shape[0]
            tried.append(b)
            if b==8:
                raise torch.cuda.OutOfMemoryError('CUDA out of memory')
            first_pixel=kw['video'][:,0,0,0,0]
            return first_pixel.unsqueeze(1)
        def build_input_ids(*a,**kw):
            return {"input_ids":torch.tensor([1,0,2]),"attention_mask":torch.tensor([1,1,1]),"index":torch.tensor([False,True,False])}
        self.engine.model=SimpleNamespace(
            generate_caption=generate_caption,
            build_input_ids=build_input_ids,
            lm=SimpleNamespace(config=SimpleNamespace(model_type="mistral"),generation_config=SimpleNamespace(use_cache=True)),
        )
        self.engine.tokenizer=SimpleNamespace(
            encode=lambda s,**kw:s.split(),
            batch_decode=lambda out,**k:[f"Val {float(row[0]):.1f}." for row in out],
        )
        self.engine.prompt='Describe 1-3 sentences';self.engine.thiet_bi='cpu'
        tensors=[torch.full((8,3,32,32),float(i),dtype=torch.float32) for i in range(8)]
        with patch.object(self.engine,'trich_8_khung_hinh',side_effect=tensors):
            out=self.engine.mo_ta_nhom(self.path,[(i,i+1) for i in range(8)])
        self.assertEqual(tried,[8,4,4])
        self.assertEqual(out,[f"Val {float(i):.1f}." for i in range(8)])


if __name__=='__main__':unittest.main()
