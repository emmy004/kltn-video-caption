import sys,csv,json,zipfile,hashlib,random,unicodedata,re,importlib.metadata
from pathlib import Path
sys.path.insert(0,r'C:\Users\MSI\Documents\Codex\task_deps\wer')
import jiwer
ROOT=Path(r'D:\kltn-video-caption\notebooks\Whisper_LoRA_140')
REF=Path(r'D:\kltn-video-caption\data\annotations\ref_transcripts.csv')
ZIP=ROOT/'whisper_lora140_checkpoint.zip'
OUT=ROOT/'WER_ket_qua';OUT.mkdir(exist_ok=True)
FILLERS={'ừm','ừ','à','ờ','ơ','um','uh','hmm'}
TOPICS=['am_thuc','du_lich','vlog','giao_duc']
LABELS=dict(zip(TOPICS,['Ẩm thực','Du lịch','Vlog đời sống','Giáo dục']))
def normalize(s,method):
 s=unicodedata.normalize('NFC',s).lower()
 if method=='project':
  s=re.sub(r'[^\w\s]',' ',s)
  return ' '.join(w for w in s.split() if w not in FILLERS)
 return ' '.join(re.sub(r'[\W_]+',' ',s).split())
def write(name,rows):
 with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with REF.open(encoding='utf-8-sig',newline='') as f:refs=list(csv.DictReader(f))
assert len({r['video_id'] for r in refs})==len(refs),'Duplicate references'
refs={r['video_id']:r['transcript'] for r in refs}
def sums(rows):return {k:sum(r[k] for r in rows) for k in ['N','S','D','I']}
def wer(c):return 100*(c['S']+c['D']+c['I'])/c['N']
def ci(rows):
 rng=random.Random(42);groups=[[r for r in rows if r['topic']==t] for t in TOPICS]
 values=sorted(wer(sums([rng.choice(g) for g in groups for _ in g])) for _ in range(5000))
 def q(p):
  pos=(len(values)-1)*p;i=int(pos);return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(pos-i)
 return q(.025),q(.975)
details=[]
with zipfile.ZipFile(ZIP) as z:
 manifest=json.loads(z.read('manifest.json'));items=manifest['identity']['items']
 assert len(items)==140 and len({x['video_id'] for x in items})==140
 for method in ['project','notebook_friend']:
  for x in items:
   vid=x['video_id'];d=json.loads(z.read(f"results/{x['split']}/{vid}.json"))
   assert d['complete'] and d['identity_hash']==manifest['identity_hash'],vid
   assert isinstance(refs.get(vid),str) and refs[vid].strip(),f'Missing reference {vid}'
   ref=normalize(refs[vid],method);hyp=normalize(d['transcript'],method)
   score=jiwer.process_words(ref,hyp)
   n=len(ref.split());assert n>0
   row={**x,'normalization':method,'N':n,'S':score.substitutions,'D':score.deletions,'I':score.insertions,'hits':score.hits}
   row.update(WER_pct=wer(row),near_token_limit=any(c.get('token_count',0)>=392 for c in d['chunks']),reference=refs[vid],hypothesis=d['transcript'],reference_normalized=ref,hypothesis_normalized=hyp)
   details.append(row)
write('chi_tiet_140_video_hai_quy_tac.csv',details)
summary=[]
for method in ['project','notebook_friend']:
 for split in ['dev','test']:
  rows=[r for r in details if r['normalization']==method and r['split']==split]
  assert len(rows)==({'dev':28,'test':112}[split])
  lo,hi=ci(rows)
  for topic in TOPICS+['total']:
   group=rows if topic=='total' else [r for r in rows if r['topic']==topic]
   assert len(group)==({'dev':7,'test':28}[split]) if topic!='total' else True
   c=sums(group)
   summary.append(dict(normalization=method,split=split,topic=topic,n_videos=len(group),**c,WER_pct=wer(c),S_pct=100*c['S']/c['N'],D_pct=100*c['D']/c['N'],I_pct=100*c['I']/c['N'],CI95_low=lo if topic=='total' else '',CI95_high=hi if topic=='total' else ''))
write('WER_tong_hop.csv',summary)
for split in ['dev','test']:
 write(f'chi_tiet_{split}.csv',[r for r in details if r['normalization']=='project' and r['split']==split])
 table=[]
 for r in summary:
  if r['normalization']=='project' and r['split']==split:
   table.append({'Chủ đề':LABELS.get(r['topic'],'Tổng (KTC 95%)'),'Số video':r['n_videos'],'Số âm tiết TC':r['N'],'WER (%)':f"{r['WER_pct']:.2f}"+(f" [{r['CI95_low']:.2f}; {r['CI95_high']:.2f}]" if r['topic']=='total' else ''),'S / D / I (%)':f"{r['S_pct']:.2f} / {r['D_pct']:.2f} / {r['I_pct']:.2f}"})
 write(f'WER_LoRA_{split}.csv',table)
 print(split,json.dumps(table,ensure_ascii=False))
notes='''# Đánh giá transcript Whisper + LoRA trên 140 video

Tham chiếu: data/annotations/ref_transcripts.csv hiện có, không sửa nội dung.
Kết quả chính WER_LoRA_dev.csv và WER_LoRA_test.csv dùng đúng chuẩn hóa của bảng 4.2 cũ: NFC, chữ thường, thay dấu câu bằng khoảng trắng, bỏ danh sách từ đệm cố định, gộp khoảng trắng. Đơn vị là âm tiết theo khoảng trắng; không phải tách từ tiếng Việt bằng bộ phân từ.
WER tổng = tổng(S+D+I)/tổng(N), không phải trung bình WER từng video.
KTC 95%: percentile bootstrap theo video, phân tầng chủ đề, 5000 lượt, seed=42.

WER_tong_hop.csv có thêm normalization=notebook_friend để kiểm tra độ nhạy: không bỏ từ đệm, thay dấu câu và dấu gạch dưới bằng khoảng trắng, giống cách chấm trong Whisper_112_Video.ipynb. Không trộn hai quy tắc trong cùng bảng so sánh.
Không có bộ lọc câu ảo giác ở lượt ASR LoRA này, do đó không ghi 0 vào cột câu ảo giác bị loại như thể đã đo.
Không kết luận LoRA tốt hơn Whisper gốc từ chênh lệch điểm cũ: cần chấm lại hai đầu ra trên đúng cùng tham chiếu, cùng chuẩn hóa; hai cách phân đoạn/suy luận hiện còn khác nhau.
Transcript near_token_limit cần đối chiếu âm thanh, không tự cắt bỏ văn bản hoặc sửa nhãn. Kết quả này chưa xác minh nhãn bằng việc nghe âm thanh.
'''
(OUT/'HUONG_DAN_KET_QUA.md').write_text(notes,encoding='utf-8')
provenance={'reference_sha256':hashlib.sha256(REF.read_bytes()).hexdigest(),'checkpoint_sha256':hashlib.sha256(ZIP.read_bytes()).hexdigest(),'checkpoint_identity_hash':manifest['identity_hash'],'jiwer_version':importlib.metadata.version('jiwer'),'bootstrap':{'replicates':5000,'seed':42,'stratified_by':'topic'},'fillers':sorted(FILLERS)}
(OUT/'evaluation_manifest.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
with zipfile.ZipFile(ROOT/'WER_LoRA_140_ket_qua.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in OUT.iterdir():z.write(p,p.name)
print('Saved:',OUT)
