"""Kiểm tra phân đoạn, bảo toàn văn bản và ví dụ dev; không dùng GPU."""
import ast
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_functions():
    notebook = json.loads((ROOT/'colab/Xu_ly_video_tren_Kaggle.ipynb').read_text(encoding='utf-8'))
    names = {'Segment', 'collect_cut_points', 'label_segments', 'merge_short', '_pick_neighbor', 'mark_gaps', 'merge_short_nonspeech', 'split_long_nonspeech', 'build_timeline', '_clip', '_dedupe', 'chuan_hoa', 'tach_tu', 'lam_sach_caption', 'kiem_tra_tieu_de', 'bo_dau_tieng_viet', 'chon_vi_du_tieu_de', 'kiem_tra_hieu_chinh'}
    nodes = [node for cell in notebook['cells'] if cell['cell_type']=='code' for node in ast.parse(''.join(cell['source'])).body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    namespace = {'dataclass': dataclass, 'SegmentType': str, 'EPS': 1e-6, 're': re, 'unicodedata': unicodedata, 'json': json,
                 'EMOJI_RE': re.compile(r'[\U0001f000-\U0001ffff]'), 'HASHTAG_RE': re.compile(r'#\S+'), 'SENT_SPLIT_RE': re.compile(r'(?<=[.!?])\s+')}
    exec(compile(ast.Module(body=nodes, type_ignores=[]),'notebook_algorithms','exec'),namespace)
    pipeline = next(node for cell in notebook['cells'] if cell['cell_type']=='code' for node in ast.parse(''.join(cell['source'])).body if isinstance(node, ast.ClassDef) and node.name=='DieuPhoiVideoCaption')
    choose = next(node for node in pipeline.body if isinstance(node,ast.FunctionDef) and node.name=='_chon_doan_hinh_anh')
    namespace.update(math=math, DO_DAI_DOAN_HINH_TOI_DA=8.0)
    exec(compile(ast.Module(body=[choose], type_ignores=[]),'visual_windows','exec'),namespace)
    return namespace


class FlowTest(unittest.TestCase):
    def test_silent_60_seconds_has_eight_complete_windows(self):
        funcs=load_functions()
        timeline=funcs['build_timeline']([], [], 60, .4, .8, .5, 8, 2.5)
        self.assertEqual(len(timeline), 8)
        self.assertTrue(all(abs(s.duration-7.5)<1e-6 for s in timeline))
        self.assertEqual((timeline[0].start,timeline[-1].end),(0,60))

    def test_timeline_matches_repository_algorithm(self):
        from src.segmentation.merge import build_timeline
        funcs=load_functions()
        speech=[(5,15),(30,45)]
        shots=[3,8,12,20,26,40,51]
        expected=build_timeline(speech,shots,60,.4,.8,.5,8,2.5)
        actual=funcs['build_timeline'](speech,shots,60,.4,.8,.5,8,2.5)
        fields=lambda s:(s.start,s.end,s.type,s.is_gap)
        self.assertEqual(list(map(fields,actual)),list(map(fields,expected)))

    def test_visual_selection_keeps_all_windows_and_maximum_duration(self):
        funcs=load_functions()
        selected=funcs['_chon_doan_hinh_anh'](None,{'timeline':[{'bat_dau':i*7.5,'ket_thuc':(i+1)*7.5} for i in range(8)]})
        self.assertEqual(len(selected),8)
        self.assertEqual(selected[-1][1],60)
        self.assertTrue(all(b-a<=8 for a,b in selected))

    def test_cleaning_keeps_lines_negation_numbers_and_later_sentences(self):
        cleaned=load_functions()['lam_sach_caption']('Không dùng 2,5 kg đường.\nChưa đun sôi. Giữ nguyên tên Đạt.')
        self.assertEqual(cleaned,'Không dùng 2,5 kg đường. Chưa đun sôi. Giữ nguyên tên Đạt.')
        self.assertEqual(load_functions()['lam_sach_caption']('**Bánh bông lan mềm xốp**'),'Bánh bông lan mềm xốp')
        self.assertEqual(load_functions()['lam_sach_caption']('Giải thích phép tính 2**3'),'Giải thích phép tính 2**3')

    def test_title_rejects_long_and_observed_malformed_output(self):
        check=load_functions()['kiem_tra_tieu_de']
        self.assertTrue(check('Bánh bông lan siêu mềm xốp, không cần ra tiệm. Công thức dễ như đùn nước sôi.'))
        self.assertFalse(check('Bánh bông lan mềm xốp bằng nồi cơm điện'))
        self.assertTrue(check('Món ăn ' * 20))

    def test_two_caption_versions_are_only_from_dev(self):
        catalog=json.loads((ROOT/'colab/mau_tieu_de_dev.json').read_text(encoding='utf-8'))
        dev=set((ROOT/'data/kltn-data/splits/dev.txt').read_text().split())
        self.assertEqual({m['video_id'] for m in catalog['vi_du']},dev)
        self.assertTrue(all(m['tieu_de_1'] and m['tieu_de_2'] for m in catalog['vi_du']))
        funcs=load_functions();funcs['MAU_TIEU_DE_DEV']=catalog['vi_du']
        chosen=funcs['chon_vi_du_tieu_de']('am_thuc',True,'Làm bánh tại nhà')
        self.assertEqual(len(chosen),2)
        self.assertTrue(all(m['video_id'] in dev and m['chu_de']=='am_thuc' for m in chosen))

    def test_whisper_uses_speech_windows_beam_five_and_original_timestamps(self):
        notebook=json.loads((ROOT/'colab/Xu_ly_video_tren_Kaggle.ipynb').read_text(encoding='utf-8'))
        cls=next(node for cell in notebook['cells'] if cell['cell_type']=='code' for node in ast.parse(''.join(cell['source'])).body if isinstance(node,ast.ClassDef) and node.name=='MoHinhWhisper')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='nhan_dang')
        calls=[]
        def transcribe(audio, **kwargs):
            calls.append((len(audio),kwargs))
            return iter([SimpleNamespace(text=' Không bỏ 2,5 kg đường. ',start=.1,end=.7)]),None
        namespace={'Path':Path, 'sf':SimpleNamespace(read=lambda *a,**kw:(np.zeros(5*16000),16000)), 'WHISPER_BEAM_SIZE':5, 'chuan_hoa':lambda t:' '.join(t.split())}
        exec(compile(ast.Module(body=[method],type_ignores=[]),'whisper_vad','exec'),namespace)
        result=namespace['nhan_dang'](SimpleNamespace(model=SimpleNamespace(transcribe=transcribe)),Path('input.wav'),cac_khoang_noi=[(1,2),(3,4)])
        self.assertEqual([x[0] for x in calls],[16000,16000])
        self.assertTrue(all(x[1]['beam_size']==5 and x[1]['vad_filter'] is False and x[1]['condition_on_previous_text'] is False for x in calls))
        self.assertEqual([r['bat_dau'] for r in result],[1.1,3.1])
        self.assertEqual(result[0]['noi_dung'],'Không bỏ 2,5 kg đường.')
        self.assertEqual(result[0]['van_ban_tho'],' Không bỏ 2,5 kg đường. ')


if __name__=='__main__':
    unittest.main()
