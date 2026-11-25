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
        # Giữ đúng mỗi Si, kể cả các cảnh ngắn; không gom xuyên qua biên cảnh.
        dense_tl=[
            {'bat_dau':0.0,'ket_thuc':2.0,'loai':'speech','khoang_lang_giua_loi':False},
            {'bat_dau':2.0,'ket_thuc':4.0,'loai':'speech','khoang_lang_giua_loi':False},
            {'bat_dau':4.0,'ket_thuc':6.0,'loai':'speech','khoang_lang_giua_loi':False},
            {'bat_dau':6.0,'ket_thuc':8.5,'loai':'non_speech','khoang_lang_giua_loi':True},
            {'bat_dau':8.5,'ket_thuc':10.5,'loai':'speech','khoang_lang_giua_loi':False},
        ]
        grouped=funcs['_chon_doan_hinh_anh'](None,{'timeline':dense_tl})
        self.assertEqual(grouped,[(d['bat_dau'],d['ket_thuc']) for d in dense_tl])

    def test_cleaning_keeps_lines_negation_numbers_and_later_sentences(self):
        cleaned=load_functions()['lam_sach_caption']('Không dùng 2,5 kg đường.\nChưa đun sôi. Giữ nguyên tên Đạt.')
        self.assertEqual(cleaned,'Không dùng 2,5 kg đường. Chưa đun sôi. Giữ nguyên tên Đạt.')
        self.assertEqual(load_functions()['lam_sach_caption']('**Bánh bông lan mềm xốp**'),'Bánh bông lan mềm xốp')
        self.assertEqual(load_functions()['lam_sach_caption']('Giải thích phép tính 2**3'),'Giải thích phép tính 2**3')

    def test_caption_structure_is_separate_from_semantic_proofreading(self):
        check=load_functions()['kiem_tra_tieu_de']
        self.assertFalse(check('Bánh bông lan mềm xốp. Thử làm tại nhà bằng nồi cơm điện.'))
        self.assertTrue(check('Một câu ngắn. Hai câu nữa. Câu thứ ba. Câu thứ tư.'))
        self.assertTrue(check('Món ngon cho bữa tối #amthuc'))
        self.assertTrue(check('Món ăn '*100))
        # Từ đúng riêng lẻ nhưng ghép sai nghĩa phải được semantic reviewer kiểm tra, không dùng regex giả từ điển.
        self.assertFalse(check('Công thức bánh dễ như đùn nước sôi'))

    def test_prompts_and_multiturn_few_shot_are_centralized(self):
        notebook=json.loads((ROOT/'colab/Xu_ly_video_tren_Kaggle.ipynb').read_text(encoding='utf-8'))
        prompt_cell=''.join(notebook['cells'][8]['source'])
        for var_name in (
            'WHISPER_INITIAL_PROMPT','PROMPT_INTERNVIDEO','SYS_EDIT','FEW_SHOT_EDIT',
            'SYS_CAN_MO_TA','FEW_SHOT_CAN_MO_TA','SYS_DICH_CANH_SRT','FEW_SHOT_DICH_CANH_SRT',
            'SYS_FUSION','HUONG_DAN_CHU_DE','SYS_CHECK_TIEU_DE','MAU_TIEU_DE_DEV','tao_hoi_thoai_tieu_de'
        ):
            self.assertIn(var_name,prompt_cell)
        ns={'json':json,'re':re,'unicodedata':unicodedata}
        ast_mod=ast.parse(prompt_cell)
        funcs_to_exec=[n for n in ast_mod.body if isinstance(n,ast.FunctionDef) and n.name=='tao_hoi_thoai_tieu_de']
        base_funcs=load_functions()
        ns.update({'chuan_hoa':base_funcs['chuan_hoa'],'bo_dau_tieng_viet':base_funcs['bo_dau_tieng_viet']})
        exec(compile(ast.Module(body=funcs_to_exec,type_ignores=[]),'prompt_builder','exec'),ns)
        turns=ns['tao_hoi_thoai_tieu_de']([
            {'video_id':'v016','chu_de':'am_thuc','co_loi':True,'ngu_canh':'Cơm tấm ngon','tieu_de_1':'Tiêu đề một','tieu_de_2':'Tiêu đề hai'},
            {'video_id':'v020','chu_de':'am_thuc','co_loi':True,'ngu_canh':'Thịt kho ngon','tieu_de_1':'Tiêu đề A','tieu_de_2':'Tiêu đề B'},
        ])
        self.assertEqual([t['role'] for t in turns],['user','assistant','user','assistant'])
        self.assertEqual(json.loads(turns[1]['content'])['tieu_de'],'Tiêu đề một')
        self.assertEqual(json.loads(turns[3]['content'])['tieu_de'],'Tiêu đề B')

    def test_extracted_whisper_adapter_detection_supports_arbitrary_folder_names(self):
        import tempfile
        notebook=json.loads((ROOT/'colab/Xu_ly_video_tren_Kaggle.ipynb').read_text(encoding='utf-8'))
        cell6=''.join(notebook['cells'][6]['source'])
        fn=next(n for n in ast.parse(cell6).body if isinstance(n,ast.FunctionDef) and n.name=='_la_adapter_whisper')
        ns={'Path':Path,'json':json}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'adapter_detect','exec'),ns)
        with tempfile.TemporaryDirectory() as tmp:
            p_custom=Path(tmp)/'datasets/user/my_lora_v1/adapter_config.json'
            p_custom.parent.mkdir(parents=True)
            p_custom.write_text('{"base_model_name_or_path":"openai/whisper-large-v3"}',encoding='utf-8')
            p_iv=Path(tmp)/'datasets/user/internvideo2_nf4/adapter_config.json'
            p_iv.parent.mkdir(parents=True)
            p_iv.write_text('{"base_model_name_or_path":"OpenGVLab/InternVideo2-Chat-8B"}',encoding='utf-8')
            self.assertTrue(ns['_la_adapter_whisper'](p_custom))
            self.assertFalse(ns['_la_adapter_whisper'](p_iv))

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
