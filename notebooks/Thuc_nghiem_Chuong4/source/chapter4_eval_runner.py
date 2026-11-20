"""Xuất báo cáo test, chặn thiếu mẫu và không chọn tham số trên test."""
import json
import sys
from pathlib import Path

import pandas as pd
from src.common.config import load_config
from src.eval.loaders import load_videos
from src.eval.report import Evaluator, write_report

config_path=Path(sys.argv[1])
cfg=load_config(config_path)
ids=(Path(cfg['paths']['splits_dir'])/'test.txt').read_text(encoding='utf-8').split()
if len(ids)!=160 or len(set(ids))!=160:
    raise ValueError('Đánh giá cuối cần đủ 160 test, không chấm một đợt nhỏ như toàn bộ test.')
meta=pd.read_csv(cfg['paths']['metadata'],encoding='utf-8-sig',keep_default_na=False)
videos=load_videos(cfg['paths']['cache'],ids)
variants=('full','ablation_t','ablation_v','ablation_tv','corr_raw','corr_text','gate_llm',
          'gate_always','gate_similarity','corr_visual')
missing=[f'{vid}/{variant}' for vid in ids for variant in variants
         if vid not in videos or videos[vid].fusion(variant) is None]
if missing:raise ValueError(f'Còn thiếu {len(missing)} kết quả, ví dụ: {missing[:12]}')

class TestEvaluator(Evaluator):
    def sweep(self, top=10):
        self._skip('Dò tham số chỉ dùng dev; test giữ nguyên cấu hình đã chốt.')

bert_fn=None
if '--bertscore' in sys.argv:
    from bert_score import BERTScorer
    scorer=BERTScorer(model_type=cfg['eval']['bertscore_model'],
        num_layers=cfg['eval']['bertscore_layers'],lang='vi',device='cuda',batch_size=8)
    def bert_fn(refs,hyps):
        _,_,f=scorer.score([h or '<rỗng>' for h in hyps],refs)
        return float(f.mean())
evaluator=TestEvaluator(videos,meta,cfg['paths']['annotations'],bert_fn)
report=evaluator.run()
for table in report.tables:
    if 'runtime' in table.key:
        table.notes.append('Có thể dùng lại tiền xử lý/cache; thời gian trong cache không đồng nghĩa thời gian chạy đầu-cuối ở phiên này.')
output=write_report(report,str(Path(cfg['paths']['results'])/'test'),'test')
summary={'n_test':160,'variants':list(variants),'bertscore':bool(bert_fn),
         'bertscore_model':cfg['eval']['bertscore_model'],'bertscore_layers':cfg['eval']['bertscore_layers'],
         'gate':cfg['gate'],'tables':[t.key for t in report.tables],'skipped':report.skipped}
(output.parent/'evaluation_manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print('Đã xuất:',output)
for reason in report.skipped:print('Chưa tính:',reason)
