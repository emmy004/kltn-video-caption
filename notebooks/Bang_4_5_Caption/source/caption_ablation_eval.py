"""Chấm caption C1/C2/C3 trên toàn tập và theo loại video."""
import argparse,csv,json
from pathlib import Path
import pandas as pd
from src.common.config import load_config
from src.eval.metrics import bleu_cider

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--bertscore',action='store_true')
    args=parser.parse_args();cfg=load_config(args.config)
    ids=(Path(cfg['paths']['splits_dir'])/'test.txt').read_text().split()
    if len(ids)!=160 or len(set(ids))!=160:raise ValueError('Chỉ đánh giá cuối khi đủ 160 test.')
    def read(path):
        with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    meta={r['video_id']:r for r in read(Path(cfg['paths']['metadata']))}
    ref_rows=read(Path(cfg['paths']['annotations'])/'ref_captions.csv')
    if len(ref_rows)!=len({r['video_id'] for r in ref_rows}):raise ValueError('Trùng ID tham chiếu')
    refs={r['video_id']:[r['caption_1'],r['caption_2']] for r in ref_rows}
    if any(v not in refs or not all(t.strip() for t in refs[v]) for v in ids):raise ValueError('Thiếu tham chiếu test.')
    speech=[v for v in ids if str(meta[v]['has_speech'])=='1'];silent=[v for v in ids if v not in speech]
    if len(speech)!=112 or len(silent)!=48:raise ValueError('Cần 112 có lời và 48 không lời.')
    scorer=None
    if args.bertscore:
        from bert_score import BERTScorer
        scorer=BERTScorer(model_type=cfg['eval']['bertscore_model'],num_layers=cfg['eval']['bertscore_layers'],
                          lang='vi',device='cuda',batch_size=8)
    outputs={}
    for variant in ('ablation_t','ablation_v','ablation_tv'):
        outputs[variant]={}
        for vid in ids:
            path=Path(cfg['paths']['cache'])/vid/f'caption_only.{variant}.json'
            if not path.is_file():raise ValueError(f'Thiếu {path}')
            outputs[variant][vid]=json.loads(path.read_text())
    table=[]
    labels={'ablation_t':'C1 — chỉ transcript','ablation_v':'C2 — chỉ hình ảnh','ablation_tv':'C3 — transcript + hình ảnh'}
    for variant in outputs:
        subsets=[('Có lời',speech)] if variant=='ablation_t' else [('Có lời',speech),('Không lời',silent),('Toàn bộ',ids)]
        for subset,group in subsets:
            hypotheses={v:outputs[variant][v]['video'].get('caption','') or '' for v in group}
            scores=bleu_cider({v:refs[v] for v in group},hypotheses)
            row={'Cấu hình':labels[variant],'Tập con':subset,'Số video':len(group),
                 **{k:round(100*value,2) for k,value in scores.items()}}
            if scorer:
                _,_,f=scorer.score([hypotheses[v] or '<rỗng>' for v in group],[refs[v] for v in group])
                row['BERTScore-F1']=round(100*float(f.mean()),2)
            row['Caption rỗng']=sum(not h.strip() for h in hypotheses.values())
            table.append(row)
    out=Path(cfg['paths']['results'])/'caption_ablation';out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(table).to_csv(out/'bang_4_5_caption_ablation.csv',index=False,encoding='utf-8-sig')
    details=[]
    for vid in ids:
        details.append({'video_id':vid,'topic':meta[vid]['topic'],'has_speech':meta[vid]['has_speech'],
            'caption_ref_1':refs[vid][0],'caption_ref_2':refs[vid][1],
            **{variant:outputs[variant][vid]['video'].get('caption','') for variant in outputs}})
    pd.DataFrame(details).to_csv(out/'chi_tiet_160_caption.csv',index=False,encoding='utf-8-sig')
    cols=list(table[0]);lines=['# Bảng 4.5 — Ablation caption','',
        '| '+' | '.join(cols)+' |','|'+'|'.join('---' for _ in cols)+'|']
    lines+=['| '+' | '.join(str(r.get(k,'')) for k in cols)+' |' for r in table]
    lines+=['','Các điểm BLEU, CIDEr và BERTScore được nhân 100, theo quy ước code báo cáo.',
        'Chỉ sinh caption cấp video với prompt đã chốt; không chạy hiệu chỉnh phụ đề hoặc cổng khoảng lặng.',
        'C1 chỉ áp dụng 112 video có lời; so sánh C1/C2/C3 trên cùng tập con này.',
        'C2/C3 có đầu vào giống nhau khi transcript trống nên dùng chung đầu ra có ghi copied_from.',
        'Caption rỗng vẫn tính điểm, không loại mẫu. CIDEr phụ thuộc tập tham chiếu; không so trực tiếp điểm ở hai tập con khác nhau để kết luận hơn kém.',
        'Bảng này chưa có kiểm định ý nghĩa thống kê; không kết luận khác biệt có ý nghĩa chỉ từ chênh lệch điểm.']
    if not scorer:lines+=['BERTScore chưa tính: bật WITH_BERTSCORE rồi chạy lại ô đánh giá.']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps({'n_test':160,'n_speech':112,'n_non_speech':48,
        'mode':'caption_only','bertscore_model':cfg['eval']['bertscore_model'],
        'bertscore_layers':cfg['eval']['bertscore_layers'],'bertscore_computed':bool(scorer),
        'scaled_by':100},ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(table).to_string(index=False));print('Đã xuất:',out)

if __name__=='__main__':main()
