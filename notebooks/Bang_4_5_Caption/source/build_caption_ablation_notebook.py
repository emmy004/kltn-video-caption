import ast,json
from pathlib import Path

original=json.loads(Path('chapter4_notebook_output/Kaggle_Thuc_Nghiem_Chuong4_160_Test.ipynb').read_text(encoding='utf-8'))
cells=[]
def md(text):cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True)))
def code(text):
    ast.parse(text);cells.append(dict(cell_type='code',metadata={},source=text.splitlines(keepends=True),execution_count=None,outputs=[]))
def old(i):return ''.join(original['cells'][i]['source'])
md('''# Bảng 4.5 — So sánh caption C1/C2/C3 trên tập test

Notebook này chỉ chạy **mô tả hình ảnh và caption cấp video** để lấy bảng ablation. Dùng lại Whisper và phân đoạn từ checkpoint bảng 4.1; không chạy hiệu chỉnh phụ đề, gate BGE-M3, full hay các phương án phụ khác. Đây là thí nghiệm caption cấp video, không thay thế kết quả đánh giá phụ đề của pipeline đầy đủ.

**Kaggle:** GPU T4, Internet On, Secret HF_TOKEN. Không cần GitHub token. Code và prompt baseline đã chốt trên dev được nhúng sẵn.

**Add Input:** kltn-data; kltn-annotations với bốn CSV; checkpoint bảng 4.1 dạng ZIP hoặc thư mục đã giải nén. Phiên chạy tiếp thì thêm caption_ablation_checkpoint.zip đã tải từ phiên trước.

C1 chỉ dùng transcript; C2 chỉ dùng mô tả InternVideo2; C3 kết hợp cả hai. So sánh ba cấu hình trên cùng 112 video test có lời. C2/C3 được chấm thêm trên 48 video không lời và toàn bộ 160 test. Khi không có transcript, C2/C3 dùng cùng đầu ra và có ghi nguồn sao chép.

Chạy thiết lập, rồi từng ô 20 video. **Tải checkpoint sau mỗi đợt**; ZIP trong working vẫn mất khi phiên mất nếu chưa tải/lưu Output. Khi khôi phục, caption và visual đã lưu được bỏ qua; video mờ của phần chưa xong có thể cần tạo lại.
''')
code(old(1).replace("WORK / 'chuong4_test'","WORK / 'caption_ablation'")+'''
ASR_CHECKPOINT = None
''')
code(old(2))
code(old(3))
code(old(4))
source=Path('caption_ablation_runtime.py').read_text(encoding='utf-8')
runner=Path('caption_ablation_runner.py').read_text(encoding='utf-8')
eval_source=Path('caption_ablation_eval.py').read_text(encoding='utf-8')
code('# Công cụ caption riêng\nCAPTION_RUNTIME = '+repr(source)+'\nCAPTION_RUNNER = '+repr(runner)+'\nCAPTION_EVAL = '+repr(eval_source)+'''
sys.path.insert(0,str(RUN_DIR))
sys.modules['chapter4_test_runtime'] = runtime
(RUN_DIR/'caption_ablation_runtime.py').write_text(CAPTION_RUNTIME,encoding='utf-8')
(RUN_DIR/'caption_ablation_runner.py').write_text(CAPTION_RUNNER,encoding='utf-8')
(RUN_DIR/'caption_ablation_eval.py').write_text(CAPTION_EVAL,encoding='utf-8')
import caption_ablation_runtime
''')
code('''# 4. Tìm dữ liệu, chọn đúng split test, nạp ASR đã lưu
import yaml
from kaggle_secrets import UserSecretsClient
os.environ['HF_TOKEN']=UserSecretsClient().get_secret('HF_TOKEN').strip()
data_source=runtime.select_one(DATASET_ROOT,(
    p.parent for p in INPUT.rglob('metadata.csv') if (p.parent/'raw_videos').is_dir()),'DATASET_ROOT')
split_dir=runtime.select_one(None,(
    p.parent for p in data_source.rglob('test.txt') if (p.parent/'dev.txt').is_file()),'SPLITS_DIR')
# Chuẩn hóa cấu trúc, hỗ trợ splits/splits như dataset đã tải lên trước đây.
data_in=RUN_DIR/'input_data'
(data_in/'splits').mkdir(parents=True,exist_ok=True)
for name in ('test.txt','dev.txt'):
    shutil.copy2(split_dir/name,data_in/'splits'/name)
shutil.copy2(data_source/'metadata.csv',data_in/'metadata.csv')
if not (data_in/'raw_videos').exists():
    (data_in/'raw_videos').symlink_to(data_source/'raw_videos',target_is_directory=True)
ann_in=runtime.select_one(ANNOTATIONS_DIR,(
    p.parent for p in INPUT.rglob('ref_captions.csv')
    if all((p.parent/n).is_file() for n in ('ref_transcripts.csv','ref_srt.csv','ref_hashtags.csv'))),'ANNOTATIONS_DIR')
run=caption_ablation_runtime.CaptionRun(RUN_DIR,FROZEN,data_in,ann_in)
restore=runtime.select_one(RESTORE_CHECKPOINT,INPUT.rglob('caption_ablation_checkpoint*.zip'),'RESTORE_CHECKPOINT',optional=True)
if restore:run.restore(restore)
if not all((run.root/'cache'/v/'asr.json').is_file() and (run.root/'cache'/v/'segments.json').is_file() for v in run.ids):
    folders=[]
    for p in INPUT.rglob('manifest.json'):
        if not (p.parent/'cache').is_dir():continue
        try:
            identity=json.loads(p.read_text(encoding='utf-8-sig')).get('identity',{})
            if set(identity.get('test_ids',[]))==set(run.ids):folders.append(p.parent)
        except (ValueError,OSError):pass
    prior=runtime.select_one(ASR_CHECKPOINT,list(INPUT.rglob('bang_4_1_checkpoint_160*.zip'))+folders,'ASR_CHECKPOINT')
    run.reuse_preprocessing(prior)
print('Đủ ASR/phân đoạn cho 160 test; prompt:',run.selection['selected_prompt'])
speech_count=sum(str(r['has_speech'])=='1' for r in run.metadata if r['video_id'] in set(run.ids))
if speech_count!=112:raise ValueError(f'Metadata cần 112 test có lời, hiện có {speech_count}.')
runtime.execute([sys.executable,'-c',
    "from huggingface_hub import hf_hub_download; "
    "[hf_hub_download(m,'config.json') for m in ['OpenGVLab/InternVideo2-Chat-8B','mistralai/Mistral-7B-Instruct-v0.3','Viet-Mistral/Vistral-7B-Chat']]; print('Quyền tải mô hình OK')"],CODE_DIR)
from IPython.display import display,FileLink
def download_checkpoint():
    path=run.checkpoint();previous=Path.cwd()
    try:
        os.chdir(WORK);display(FileLink(path.name))
    finally:os.chdir(previous)
    print('Tải từ Output:',path)
''')
md('''## Tám đợt chạy caption

Mỗi đợt làm mờ những video chưa có mô tả, sinh visual một lần rồi dùng chung cho C2/C3; Vistral chỉ gọi prompt cấp video. Mô hình Vistral được nạp một lần cho cả ba phương án trong đợt. Không đưa caption tham chiếu vào prompt sinh.

Chạy lại đợt đang dở để tiếp tục. Nếu lỗi giữa lúc sinh caption, ô vẫn đóng checkpoint chứa các JSON đã ghi. Caption rỗng hoặc lỗi định dạng được giữ để đánh giá, không tự loại video.
''')
for n in range(1,9):code(f'# Đợt {n}/8 — 20 video test\nrun.run_batch({n})\ndownload_checkpoint()\n')
code('''# Kiểm tra tiến độ và tải checkpoint khi kernel rảnh
print('Đã xong:',sum(run.complete(v) for v in run.ids),'/160')
download_checkpoint()
''')
code('''# 5. Cài môi trường đánh giá riêng SAU khi đã chạy các đợt
# Không đổi thư viện của InternVideo2 trong môi trường pipeline.
EVAL_PYTHON=RUN_DIR/'eval_venv/bin/python'
runtime.execute([sys.executable,'-m','venv','--without-pip','--system-site-packages',str(EVAL_PYTHON.parent.parent)],CODE_DIR)
eval_pip=[sys.executable,'-m','pip','--python',str(EVAL_PYTHON)]
runtime.execute(eval_pip+['install','-q','bert-score==0.3.13','pycocoevalcap','jiwer',
                         'transformers>=4.41,<5','peft>=0.17,<1','pandas','pyyaml'],CODE_DIR)
(RUN_DIR/'packages_eval.txt').write_text(subprocess.check_output(eval_pip+['freeze'],text=True),encoding='utf-8')
''')
code('''# 6. Chấm BLEU-1/4, CIDEr và BERTScore; cần đủ 160 test
if not all(run.complete(v) for v in run.ids):raise ValueError('Chạy đủ 8 đợt trước khi chấm bảng cuối.')
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONIOENCODING='utf-8',PYTHONPATH=str(CODE_DIR))
env.pop('KLTN_DATA_ROOT',None)
cmd=[EVAL_PYTHON,'-u',RUN_DIR/'caption_ablation_eval.py','--config',run.config_path]
if WITH_BERTSCORE:cmd.append('--bertscore')
try:runtime.execute(cmd,CODE_DIR,env)
finally:download_checkpoint()
import pandas as pd
result_dir=run.root/'results/caption_ablation'
display(pd.read_csv(result_dir/'bang_4_5_caption_ablation.csv',encoding='utf-8-sig'))
''')
code('''# 7. ZIP kết quả để gửi điền vào báo cáo
result_dir=run.root/'results/caption_ablation'
if not (result_dir/'manifest.json').is_file():raise ValueError('Chạy đánh giá thành công trước.')
destination=WORK/'bang_4_5_caption_ket_qua.zip'
with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as z:
    for p in result_dir.rglob('*'):
        if p.is_file():z.write(p,p.relative_to(result_dir))
    z.write(FROZEN/'selection.json','dev_selection.json')
    for name in ('packages_pipeline.txt','packages_eval.txt','annotation_hashes.json'):
        p=RUN_DIR/name
        if p.exists():z.write(p,name)
previous=Path.cwd()
try:
    os.chdir(WORK);display(FileLink(destination.name))
finally:os.chdir(previous)
print('Tải từ Output:',destination)
''')
for i,c in enumerate(cells):c['id']=f'caption-ablation-{i:02d}'
n=dict(nbformat=4,nbformat_minor=5,metadata=original['metadata'],cells=cells)
out=Path('caption_ablation_notebook_output');out.mkdir(exist_ok=True)
(out/'Kaggle_Bang_4_5_Caption_C1_C2_C3.ipynb').write_text(json.dumps(n,ensure_ascii=False,indent=1),encoding='utf-8')
(out/'HUONG_DAN.txt').write_text('BẢNG CAPTION C1/C2/C3\nKaggle: GPU T4, Internet On, HF_TOKEN.\nInput: kltn-data, kltn-annotations (4 CSV), checkpoint bảng 4.1 (ZIP hoặc thư mục).\nChạy thiết lập rồi lần lượt 8 đợt 20 video. Tải caption_ablation_checkpoint.zip sau mỗi đợt.\nPhiên mới thêm checkpoint này vào Input, chạy thiết lập và đợt dở.\nChỉ sinh caption cấp video: không hiệu chỉnh phụ đề, không gate, không đánh giá SRT.\nSau đủ 160 video, cài môi trường đánh giá riêng rồi chấm điểm và tải bang_4_5_caption_ket_qua.zip.\nSo C1/C2/C3 trên cùng 112 video có lời; C2/C3 có thêm số liệu 48 không lời và tổng 160.\nChưa chạy mô hình thật trên Kaggle; đã kiểm tra cú pháp và luồng giả lập cục bộ.\n',encoding='utf-8-sig')
print('Created:',len(cells),'cells.')
