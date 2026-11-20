import ast
import base64
import hashlib
import json
import zipfile
from pathlib import Path

project=Path('D:/kltn-video-caption')
archive=project/'notebooks/Dev_ cấu hình/dev40_selected_config.zip'
payload=base64.b64encode(archive.read_bytes()).decode()
payload_sha=hashlib.sha256(archive.read_bytes()).hexdigest()
cells=[]
def md(text):cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True)))
def code(text):
    ast.parse(text)
    cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text.splitlines(keepends=True)))
md('''# Chương 4 — thực nghiệm 160 video test

Notebook dùng nguyên gói code, mô hình và prompt đã chốt trên 40 dev: **baseline, d_min=1.0, theta=0.9**. Gói này nhúng sẵn, không cần GitHub token hay clone repo. Cần **HF_TOKEN**, Internet và GPU T4; mỗi tiến trình dùng GPU 0.

**Add Input trước khi chạy:**
1. `kltn-data`: metadata.csv, raw_videos/, splits/dev.txt, splits/test.txt.
2. `kltn-annotations`: ref_captions.csv mới, ref_transcripts.csv, ref_srt.csv, ref_hashtags.csv.
3. Tùy chọn dataset checkpoint có **bang_4_1_checkpoint_160.zip** để dùng lại ASR/phân đoạn nếu code và cấu hình khớp.
4. Phiên chạy tiếp: thêm **chuong4_test_checkpoint.zip** đã tải từ phiên trước, điền RESTORE_CHECKPOINT nếu có nhiều bản.

Chạy các ô thiết lập, cài thư viện và cài môi trường gate; sau đó từng ô đợt 1–8, mỗi ô 20 video. Tải checkpoint sau mỗi đợt. Khi mất phiên, tạo phiên mới, thêm checkpoint vào Input, chạy lại các ô thiết lập rồi chạy lại đợt đang dở; kết quả đã có sẽ được bỏ qua.

**Checkpoint trong /kaggle/working vẫn mất nếu phiên mất mà chưa tải/lưu Output.** Mỗi bước tạo ZIP tích lũy; không cần chạy lại mô hình để tạo ZIP. Notebook không giữ phiên Kaggle thay bạn.

Chỉ chạy ô đánh giá cuối sau đủ 8 đợt. Giữ nguyên prompt/ngưỡng khi chạy test. Bảng mô tả cảnh cần thêm ref_scenes.csv; bảng cổng cần gap_labels.csv thuộc test. Thiếu nhãn thì báo chưa tính, không tự tạo số liệu.
''')
code('''# 1. Thiết lập — thường chỉ cần giữ mặc định
from pathlib import Path
import os, sys, json, base64, hashlib, io, zipfile, shutil, subprocess

WORK = Path('/kaggle/working')
INPUT = Path('/kaggle/input')
RUN_DIR = WORK / 'chuong4_test'
DATASET_ROOT = None
ANNOTATIONS_DIR = None
RESTORE_CHECKPOINT = None  # Đường dẫn ZIP test phiên trước nếu có nhiều bản
PREPROCESS_CHECKPOINT = None  # ZIP bảng 4.1, hoặc 'skip' để chạy mới
INCLUDE_MEDIA_IN_CHECKPOINT = False  # True: ZIP lớn hơn, giữ cả video mờ/audio
WITH_BERTSCORE = True
RUN_DIR.mkdir(parents=True, exist_ok=True)
''')
code('# Bộ công cụ điều phối nhúng sẵn\nRUNTIME_SOURCE = '+repr(Path('chapter4_test_runtime.py').read_text(encoding='utf-8'))+'''
helper = RUN_DIR / 'chapter4_test_runtime.py'
helper.write_text(RUNTIME_SOURCE, encoding='utf-8')
import importlib.util
spec = importlib.util.spec_from_file_location('chapter4_test_runtime', helper)
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)
''')
code('# 2. Khôi phục gói cấu hình đã chốt — không đổi prompt/ngưỡng\nFROZEN_PAYLOAD = '+repr(payload)+'\nFROZEN_SHA256 = '+repr(payload_sha)+'''
frozen_bytes = base64.b64decode(FROZEN_PAYLOAD)
assert hashlib.sha256(frozen_bytes).hexdigest() == FROZEN_SHA256
FROZEN = RUN_DIR / 'frozen'
with zipfile.ZipFile(io.BytesIO(frozen_bytes)) as z:
    runtime.safe_extract(z, FROZEN)
CODE_DIR = FROZEN / 'code'
(RUN_DIR / 'plain_runner.py').write_text(
    "import runpy,random; import numpy as np; import torch; random.seed(42); np.random.seed(42); torch.manual_seed(42); runpy.run_module('src.pipeline',run_name='__main__')",
    encoding='utf-8')
print('Code/prompt từ gói đã chốt:', FROZEN_SHA256)
''')
code('''# 3. Cài thư viện pipeline; chạy trước khi import torch/transformers trong kernel
requirements = (FROZEN / 'requirements-colab.txt').read_text(encoding='utf-8')
requirements = requirements.replace('sentencepiece==0.1.99', 'sentencepiece==0.2.1')
req = RUN_DIR / 'requirements-kaggle.txt'
req.write_text(requirements, encoding='utf-8')
pip = [sys.executable, '-m', 'pip', 'install', '-q']
runtime.execute(pip + ['faster-whisper==1.1.0','silero-vad==5.1.2','soundfile',
    'scenedetect==0.6.5','jiwer','pyyaml','scikit-learn','pandas'], CODE_DIR)
runtime.execute(pip + ['--only-binary=sentencepiece','-r',str(req)], CODE_DIR)
runtime.execute(pip + ['--force-reinstall','--no-deps','transformers==4.39.1','peft==0.5.0'], CODE_DIR)
runtime.execute(['nvidia-smi','--query-gpu=name,memory.total','--format=csv'], CODE_DIR)
runtime.execute([sys.executable,'-c',
    "import torch,transformers,sentencepiece; assert torch.cuda.is_available(); print(torch.__version__,transformers.__version__,sentencepiece.__version__)"], CODE_DIR)
(RUN_DIR/'packages_pipeline.txt').write_text(subprocess.check_output(
    [sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
''')
code('''# 4. Đọc Input và kiểm tra dữ liệu
import yaml
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN').strip()
data_in = runtime.select_one(DATASET_ROOT, (
    p.parent for p in INPUT.rglob('metadata.csv')
    if (p.parent/'raw_videos').is_dir() and (p.parent/'splits/test.txt').is_file()
    and (p.parent/'splits/dev.txt').is_file()), 'DATASET_ROOT')
ann_in = runtime.select_one(ANNOTATIONS_DIR, (
    p.parent for p in INPUT.rglob('ref_captions.csv')
    if all((p.parent/name).is_file() for name in ('ref_transcripts.csv','ref_srt.csv','ref_hashtags.csv'))),
    'ANNOTATIONS_DIR')
run = runtime.TestRun(RUN_DIR,FROZEN,data_in,ann_in,INCLUDE_MEDIA_IN_CHECKPOINT)
restore = runtime.select_one(RESTORE_CHECKPOINT, INPUT.rglob('chuong4_test_checkpoint*.zip'),
                              'RESTORE_CHECKPOINT',optional=True)
if restore:
    run.restore(restore)
elif PREPROCESS_CHECKPOINT != 'skip':
    prior_candidates = list(INPUT.rglob('bang_4_1_checkpoint_160*.zip')) + [p.parent for p in INPUT.rglob('manifest.json')
        if p.parent.name.startswith('bang_4_1_checkpoint_160') and (p.parent/'cache').is_dir()]
    prior = runtime.select_one(PREPROCESS_CHECKPOINT, prior_candidates,
                               'PREPROCESS_CHECKPOINT',optional=True)
    if prior:
        try:
            run.reuse_preprocessing(prior)
        except ValueError as error:
            print('Không dùng cache 4.1:',error,'Notebook sẽ chạy tiền xử lý mới.')
print('Dữ liệu:',data_in)
print('Annotations:',ann_in)
print('Test:',len(run.ids),'video; không chạy dev.')
print('Prompt:',run.selection['selected_prompt'],'Ngưỡng:',run.cfg['gate']['d_min'],run.cfg['gate']['theta'])
runtime.execute([sys.executable,'-c',
    "from huggingface_hub import hf_hub_download; "
    "models=['OpenGVLab/InternVideo2-Chat-8B','mistralai/Mistral-7B-Instruct-v0.3','Viet-Mistral/Vistral-7B-Chat']; "
    "[hf_hub_download(m,'config.json') for m in models]; print('Quyền tải mô hình: OK')"],CODE_DIR)
''')
code('''# 5. Môi trường riêng cho BGE-M3 và đánh giá; tránh xung đột InternVideo2
gate_python = run.gate_python
runtime.execute([sys.executable,'-m','venv','--without-pip','--system-site-packages',
                 str(gate_python.parent.parent)],CODE_DIR)
gate_pip = [sys.executable,'-m','pip','--python',str(gate_python)]
runtime.execute(gate_pip+['install','-q','sentence-transformers==3.3.1',
    'transformers>=4.41,<5','peft>=0.17,<1','bert-score','pycocoevalcap','jiwer',
    'scikit-learn','pandas','pyyaml'],CODE_DIR)
runtime.execute([gate_python,'-c',
    "import sys; assert sys.prefix!=sys.base_prefix; import sentence_transformers,bert_score; from pycocoevalcap.cider.cider import Cider; print('Gate/eval environment ready')"],CODE_DIR)
(RUN_DIR/'packages_gate.txt').write_text(subprocess.check_output(gate_pip+['freeze'],text=True),encoding='utf-8')
from IPython.display import display, FileLink
def download_checkpoint():
    path = run.checkpoint()
    previous = Path.cwd()
    try:
        os.chdir(WORK)
        display(FileLink(path.relative_to(WORK).as_posix()))
    finally:
        os.chdir(previous)
    print('Nếu link không tải: mở Output > /kaggle/working > chuong4_test_checkpoint.zip')
''')
md('''## Chạy từng đợt 20 video

Mỗi đợt chạy tiền xử lý còn thiếu → InternVideo2 → BGE-M3 → các phương án fusion → xuất phụ đề, caption, hashtag. Mỗi phương án là thí nghiệm cố định, không điều chỉnh theo điểm test. Các cấu hình tương đương được sao chép có ghi nguồn.

Chạy lại ô đợt đang dở để tiếp tục. Mỗi tiến trình lưu kết quả theo video; checkpoint tích lũy được cập nhật sau từng bước và khi lỗi. ZIP mặc định bỏ audio/video nặng: media của video chưa xong có thể phải tạo lại sau khi khôi phục, nhưng cache ASR/visual/fusion đã lưu được giữ.
''')
for batch in range(1,9):
    code(f'# Đợt {batch}/8 — video thứ {(batch-1)*20+1} đến {batch*20} trong test\nrun.run_batch({batch})\ndownload_checkpoint()\n')
code('''# Xem tiến độ hoặc tạo checkpoint lại bất cứ lúc nào kernel đang rảnh
completed = [v for v in run.ids if run.complete(v)]
print(f'Hoàn tất {len(completed)}/160 video')
print('Còn thiếu:',[v for v in run.ids if v not in completed])
download_checkpoint()
''')
md('''## Đánh giá sau khi đủ 160 video

Ô dưới xuất các bảng CSV UTF-8, per_video.csv và report.md. Chấm caption bằng BLEU-1/4, CIDEr, BERTScore; WER dùng transcript tham chiếu. Tham chiếu 200 video được lọc theo đúng 160 mã test.

Không dùng ref_captions.csv để suy diễn đáp án mô tả từng cảnh: ref_scenes.csv và gap_labels.csv phải là nhãn riêng nếu muốn tính các bảng đó. Chưa có thì báo rõ phần chưa tính. ref_srt/ref_hashtags được giữ trong dữ liệu, nhưng bộ đánh giá hiện tại không có bảng riêng chấm hai loại file này.

Thời gian cache có thể đến từ phiên khác hoặc bước dùng lại, vì vậy không lấy tổng thời gian ô làm thời gian đầu-cuối mới cho 160 video. Các bảng đánh số 4.x cần khớp lại với báo cáo của nhóm.
''')
eval_src=Path('chapter4_eval_runner.py').read_text(encoding='utf-8')
code('# 6. Xuất các bảng chương 4\nEVAL_SOURCE = '+repr(eval_src)+'''
if not all(run.complete(v) for v in run.ids):
    raise ValueError('Chưa đủ 160 video. Chạy các đợt còn thiếu trước khi đánh giá cuối.')
eval_path = CODE_DIR / 'evaluate_test_final.py'
eval_path.write_text(EVAL_SOURCE,encoding='utf-8')
env = dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONIOENCODING='utf-8')
env.pop('KLTN_DATA_ROOT',None)
command = [str(run.gate_python),'-u',str(eval_path),str(run.config_path)]
if WITH_BERTSCORE:
    command.append('--bertscore')
try:
    runtime.execute(command,CODE_DIR,env)
finally:
    download_checkpoint()
result_dir = run.root / 'results/test'
for path in sorted((result_dir/'tables').glob('*.csv')):
    print(path.name)
    display(__import__('pandas').read_csv(path,encoding='utf-8-sig').head(20))
print('Báo cáo:',result_dir/'report.md')
''')
code('''# 7. ZIP kết quả đánh giá gọn để tải về máy
report_dir = run.root / 'results/test'
if not (report_dir/'evaluation_manifest.json').is_file():
    raise ValueError('Chạy ô đánh giá thành công trước.')
dest = WORK / 'chuong4_test_ket_qua.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
    for p in report_dir.rglob('*'):
        if p.is_file():z.write(p,p.relative_to(report_dir))
    z.write(FROZEN/'selection.json','dev_selection.json')
    z.write(RUN_DIR/'annotation_hashes.json','annotation_hashes.json')
    for name in ('packages_pipeline.txt','packages_gate.txt','timings.json','reused_preprocessing.json'):
        p=RUN_DIR/name
        if p.exists():z.write(p,name)
previous=Path.cwd()
try:
    os.chdir(WORK)
    display(FileLink(dest.name))
finally:
    os.chdir(previous)
print('Tải trong Output:',dest)
''')
n=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11')),cells=cells)
for i,c in enumerate(cells):c['id']=f'chapter4-{i:02d}'
out=Path('chapter4_notebook_output');out.mkdir(exist_ok=True)
(out/'Kaggle_Thuc_Nghiem_Chuong4_160_Test.ipynb').write_text(json.dumps(n,ensure_ascii=False,indent=1),encoding='utf-8')
(out/'HUONG_DAN.txt').write_text('Import notebook lên Kaggle; GPU T4, Internet On, Secret HF_TOKEN.\nInput bắt buộc: kltn-data và kltn-annotations (4 CSV).\nInput tùy chọn: bang_4_1_checkpoint_160.zip nếu muốn dùng lại ASR/phân đoạn có provenance khớp.\nCode và cấu hình dev đã nhúng, không cần GitHub token.\nChạy ô thiết lập 1–5, rồi từng ô đợt 1–8; mỗi đợt 20 video. Tải chuong4_test_checkpoint.zip sau mỗi đợt.\nPhiên mới: thêm checkpoint test ZIP vào Input, chạy lại thiết lập, chạy đợt dở.\nSau đủ 160 video chạy ô đánh giá và tải chuong4_test_ket_qua.zip.\nCác nhãn cảnh/cổng test chưa có thì bảng liên quan chưa tính; không tự suy ra nhãn.\nNotebook đã kiểm tra luồng bằng fixture cục bộ; chưa chạy mô hình thật trên Kaggle.\n',encoding='utf-8-sig')
print('Created:',len(cells),'cells; embedded frozen SHA256:',payload_sha)
