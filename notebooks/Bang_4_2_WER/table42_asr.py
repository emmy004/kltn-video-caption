"""Tính bảng 4.2 từ cache Whisper, không gọi mô hình."""
from __future__ import annotations
import csv
import hashlib
import json
import random
import re
import unicodedata
import zipfile
from pathlib import Path

TOPICS=('am_thuc','du_lich','vlog','giao_duc')
LABELS=dict(am_thuc='Ẩm thực',du_lich='Du lịch',vlog='Vlog đời sống',giao_duc='Giáo dục')
FILLERS={'ừm','ừ','à','ờ','ơ','um','uh','hmm'}

def normalize_for_wer(text):
    text=unicodedata.normalize('NFC',text).lower()
    text=re.sub(r'[^\w\s]',' ',text,flags=re.UNICODE)
    text=' '.join(w for w in text.split() if w.lower().strip('.,!?') not in FILLERS)
    return re.sub(r'\s+',' ',text).strip()

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write_csv(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def select_one(override,candidates,label):
    if override:
        p=Path(override)
        if not p.exists():raise FileNotFoundError(p)
        return p
    found=sorted(set(candidates))
    if len(found)!=1:raise ValueError(f'Điền {label} ở ô 1. Tìm thấy: {found}')
    return found[0]

class Cache:
    def __init__(self,path):
        self.path=Path(path)
        self.archive=zipfile.ZipFile(path) if self.path.is_file() else None
        if self.archive:
            names=self.archive.namelist()
            roots={name.split('cache/',1)[0] for name in names if re.search(r'(^|/)cache/v\d+/asr\.json$',name)}
            if len(roots)!=1:raise ValueError(f'ZIP phải chứa đúng một cache/: {roots}')
            self.prefix=next(iter(roots))
        else:
            self.prefix=''
            if self.path.name=='cache':self.path=self.path.parent
        self.manifest={}
        for name in ('manifest.json','checkpoint_manifest.json'):
            data=self.optional_json(name)
            if data is not None:self.manifest=data;break

    def optional_json(self,name):
        try:
            raw=self.archive.read(name) if self.archive else (self.path/name).read_bytes()
            return json.loads(raw.decode('utf-8-sig'))
        except (KeyError,FileNotFoundError):return None

    def asr(self,vid):
        name=self.prefix+f'cache/{vid}/asr.json' if self.archive else f'cache/{vid}/asr.json'
        value=self.optional_json(name)
        if value is None:raise ValueError(f'Thiếu ASR {vid}; không thể bỏ video này khi tính bảng 4.2.')
        if not isinstance(value.get('results'),list):raise ValueError(f'{vid}: sai cấu trúc asr.json')
        return value

    def close(self):
        if self.archive:self.archive.close()

def validate(data_root,reference_path,cache):
    root=Path(data_root)
    test=(root/'splits/test.txt').read_text(encoding='utf-8-sig').split()
    dev=(root/'splits/dev.txt').read_text(encoding='utf-8-sig').split()
    if len(test)!=160 or len(set(test))!=160 or len(dev)!=40 or len(set(dev))!=40 or set(test)&set(dev):
        raise ValueError('Cần đúng 160 test, 40 dev và không giao nhau.')
    rows=read_csv(root/'metadata.csv')
    if len(rows)!=200 or {r['video_id'] for r in rows}!=set(test+dev):raise ValueError('Metadata thiếu/trùng/sai ID.')
    by_id={r['video_id']:r for r in rows}
    selected=[by_id[v] for v in test if str(by_id[v]['has_speech']).strip()=='1']
    counts={t:sum(r['topic']==t for r in selected) for t in TOPICS}
    if len(selected)!=112 or any(n!=28 for n in counts.values()):
        raise ValueError(f'Tập test có lời cần 112 video, mỗi chủ đề 28: {counts}')
    references=read_csv(reference_path)
    ref={}
    for row in references:
        if row['video_id'] in ref:raise ValueError(f'Trùng tham chiếu: {row["video_id"]}')
        ref[row['video_id']]=row
    for row in selected:
        vid=row['video_id']
        if vid not in ref or not normalize_for_wer(ref[vid].get('transcript','')):
            raise ValueError(f'{vid}: thiếu transcript tham chiếu hợp lệ, không tự bỏ mẫu.')
        cache.asr(vid)
    identity=cache.manifest.get('identity',{})
    if identity:
        saved=identity.get('test_ids',identity.get('ids'))
        if saved and set(saved)!=set(test):raise ValueError('Checkpoint khác danh sách test.')
        expected=identity.get('metadata_sha256')
        actual=hashlib.sha256((root/'metadata.csv').read_bytes()).hexdigest()
        if expected and expected!=actual:
            print('Lưu ý: byte của metadata khác bản trong checkpoint; danh sách test vẫn khớp. '
                  'Bảng nhóm theo metadata hiện tại; kiểm tra lại nếu đã thay video hoặc nhãn.')
    return selected,ref

def quantile(values,p):
    a=sorted(values); pos=(len(a)-1)*p;lo=int(pos);hi=min(lo+1,len(a)-1)
    return a[lo]+(a[hi]-a[lo])*(pos-lo)

def bootstrap_ci(details,n=5000,seed=42):
    rng=random.Random(seed)
    groups=[[r for r in details if r['topic']==t] for t in TOPICS]
    values=[]
    for _ in range(n):
        sample=[rng.choice(g) for g in groups for _ in g]
        values.append(100*sum(r['S']+r['D']+r['I'] for r in sample)/sum(r['N'] for r in sample))
    return quantile(values,.025),quantile(values,.975)

def evaluate(data_root,reference_path,checkpoint,out_dir,n_bootstrap=5000):
    import jiwer
    cache=Cache(checkpoint)
    try:
        selected,refs=validate(data_root,reference_path,cache)
        details=[]
        for row in selected:
            vid=row['video_id'];asr=cache.asr(vid)
            parts=asr['results']
            if len({int(p['segment_idx']) for p in parts})!=len(parts):raise ValueError(f'{vid}: trùng segment_idx')
            hypothesis=' '.join(p['norm_text'] for p in sorted(parts,key=lambda p:int(p['segment_idx'])) if p.get('norm_text'))
            reference=normalize_for_wer(refs[vid]['transcript']);hypothesis=normalize_for_wer(hypothesis)
            score=jiwer.process_words(reference,hypothesis)
            n=len(reference.split());s,d,i=score.substitutions,score.deletions,score.insertions
            dropped=None if any('dropped_hallucinations' not in p for p in parts) else sum(len(p['dropped_hallucinations']) for p in parts)
            details.append(dict(video_id=vid,topic=row['topic'],N=n,S=s,D=d,I=i,WER_pct=100*(s+d+i)/n,
                dropped_hallucinations=dropped,reference_normalized=reference,hypothesis_normalized=hypothesis,
                reference_reviewed=refs[vid].get('reviewed',''),reference_source=refs[vid].get('source','')))
        lower,upper=bootstrap_ci(details,n_bootstrap)
        table=[]
        for topic in (*TOPICS,'total'):
            group=details if topic=='total' else [r for r in details if r['topic']==topic]
            n=sum(r['N'] for r in group);s=sum(r['S'] for r in group);d=sum(r['D'] for r in group);i=sum(r['I'] for r in group)
            dropped=None if any(r['dropped_hallucinations'] is None for r in group) else sum(r['dropped_hallucinations'] for r in group)
            wer=100*(s+d+i)/n
            table.append({'Chủ đề':'Tổng (KTC 95%)' if topic=='total' else LABELS[topic],
                'Số video':len(group),'Số âm tiết TC':n,
                'WER (%)':f'{wer:.2f} [{lower:.2f}; {upper:.2f}]' if topic=='total' else f'{wer:.2f}',
                'S / D / I (%)':f'{100*s/n:.2f} / {100*d/n:.2f} / {100*i/n:.2f}',
                'Câu ảo giác bị loại':'Không có log' if dropped is None else dropped})
        out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
        write_csv(out/'bang_4_2_WER_test.csv',table)
        write_csv(out/'chi_tiet_112_video.csv',details)
        numeric=[]
        for topic in (*TOPICS,'total'):
            group=details if topic=='total' else [r for r in details if r['topic']==topic]
            sums={k:sum(r[k] for r in group) for k in ('N','S','D','I')}
            numeric.append(dict(topic=topic,n_videos=len(group),**sums,
                WER_pct=100*(sums['S']+sums['D']+sums['I'])/sums['N'],
                CI95_low=lower if topic=='total' else '',CI95_high=upper if topic=='total' else ''))
        write_csv(out/'bang_4_2_so_lieu_goc.csv',numeric)
        manifest={'split':'test','n_speech_videos':112,'n_all_test':160,
            'normalization':'NFC, lowercase, punctuation to spaces, remove fixed filler list, collapse whitespace; syllable units',
            'wer_aggregation':'micro: sum(S+D+I)/sum(N), not average video WER',
            'confidence_interval':{'method':'percentile bootstrap by video, stratified by topic','replicates':n_bootstrap,'seed':42},
            'reference':str(reference_path),'reference_sha256':hashlib.sha256(Path(reference_path).read_bytes()).hexdigest(),
            'metadata_sha256':hashlib.sha256((Path(data_root)/'metadata.csv').read_bytes()).hexdigest(),
            'checkpoint':str(checkpoint),'checkpoint_identity':cache.manifest.get('identity',{}),
            'reference_review_note':'Notebook không xác minh việc nghe/duyệt nhãn; nguồn và trạng thái nếu có nằm trong CSV chi tiết.',
            'hallucination_note':'Đếm phần văn bản trong dropped_hallucinations bị bộ lọc gắn cờ và loại, không phải số câu được người xác nhận là ảo giác.'}
        (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        columns=list(table[0]);md=['# Bảng 4.2 — Whisper-large-v3 trên 112 video test có lời','',
            '| '+' | '.join(columns)+' |','|'+'|'.join('---' for _ in columns)+'|']
        md+=['| '+' | '.join(str(row[k]) for k in columns)+' |' for row in table]
        md+=['','WER tổng tính bằng tổng lỗi chia tổng âm tiết tham chiếu; S/D/I cũng chia cùng mẫu số.',
            f'KTC 95%: bootstrap {n_bootstrap} lượt theo video, phân tầng chủ đề, seed=42.',
            'Cột ảo giác là số phần văn bản bị quy tắc lọc gắn cờ và loại; cần kiểm tra thủ công nếu muốn khẳng định đó là ảo giác.',
            'Chất lượng tham chiếu phải được nhóm đối chiếu âm thanh trước khi dùng làm kết quả chính thức.']
        (out/'bang_4_2.md').write_text('\n'.join(md),encoding='utf-8')
        return table,details
    finally:cache.close()
