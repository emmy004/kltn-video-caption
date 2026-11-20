import ast,json
from pathlib import Path

cells=[]
def md(text):cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True)))
def code(text):
    ast.parse(text)
    cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text.splitlines(keepends=True)))
md('''# Bảng 4.2 — WER của Whisper trên 112 video test có lời

Notebook nhẹ chỉ **đọc ASR đã lưu rồi tính điểm**, không chạy lại Whisper, InternVideo2 hay Vistral. Dùng CPU, không cần GPU, HF_TOKEN hoặc GitHub token.

**Add Input:**
1. `kltn-data`, có metadata.csv và splits/dev.txt, splits/test.txt.
2. `kltn-annotations`, có ref_transcripts.csv.
3. Dataset checkpoint có **bang_4_1_checkpoint_160.zip** hoặc thư mục đã giải nén cùng tên. Có thể dùng chuong4_test_checkpoint.zip nếu đã có ASR đầy đủ.

Chạy tuần tự các ô. Kết quả gồm bảng 4.2 theo bốn chủ đề và dòng tổng, số lỗi S/D/I, khoảng tin cậy 95% của WER tổng, log bộ lọc và chi tiết 112 video. Chỉ đánh giá test; 40 dev không được đưa vào tính điểm. Thiếu một video/tham chiếu thì dừng, không âm thầm bỏ mẫu.

Mẫu số WER là **âm tiết tách theo khoảng trắng sau chuẩn hóa**, giống code dự án. Điểm tổng lấy tổng lỗi/tổng âm tiết, không lấy trung bình điểm video. KTC 95% dùng bootstrap theo video, phân tầng chủ đề.
''')
code('''# 1. Đường dẫn — để None nếu mỗi loại Input chỉ có một bản
from pathlib import Path
import os, sys, subprocess, json, zipfile, importlib.util
INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working/bang_4_2')
DATASET_ROOT = None
REF_TRANSCRIPTS = None
ASR_CHECKPOINT = None
N_BOOTSTRAP = 5000
''')
code('''# 2. Chỉ cài bộ tính WER nhẹ; không cài thư viện mô hình
subprocess.run([sys.executable,'-m','pip','install','-q','jiwer==4.0.0'],check=True)
import jiwer
print('Bộ tính WER đã sẵn sàng; không cần GPU.')
''')
code('# 3. Bộ tính bảng 4.2 nhúng sẵn\nHELPER_SOURCE = '+repr(Path('table42_asr.py').read_text(encoding='utf-8'))+'''
helper_path = Path('/kaggle/working/table42_asr.py')
helper_path.write_text(HELPER_SOURCE,encoding='utf-8')
spec = importlib.util.spec_from_file_location('table42_asr',helper_path)
asr_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(asr_eval)
''')
code('''# 4. Tìm Input và xác nhận đủ 112 video có lời
data_in = asr_eval.select_one(DATASET_ROOT,(
    p.parent for p in INPUT.rglob('metadata.csv')
    if (p.parent/'splits/test.txt').is_file() and (p.parent/'splits/dev.txt').is_file()),'DATASET_ROOT')
refs = asr_eval.select_one(REF_TRANSCRIPTS,INPUT.rglob('ref_transcripts.csv'),'REF_TRANSCRIPTS')
archives = list(INPUT.rglob('bang_4_1_checkpoint_160*.zip'))
folders = [p.parent for p in INPUT.rglob('manifest.json')
           if (p.parent/'cache').is_dir()
           and any((p.parent/'cache').glob('*/asr.json'))]
primary = archives + folders
fallback = list(INPUT.rglob('chuong4_test_checkpoint*.zip'))
checkpoint = asr_eval.select_one(ASR_CHECKPOINT,primary or fallback,'ASR_CHECKPOINT')
cache = asr_eval.Cache(checkpoint)
try:
    selected, reference_rows = asr_eval.validate(data_in,refs,cache)
    print('Dữ liệu:',data_in)
    print('Tham chiếu:',refs)
    print('Checkpoint:',checkpoint)
    print('Hợp lệ:',len(selected),'video có lời; mỗi chủ đề 28 video.')
finally:
    cache.close()
''')
code('''# 5. Tính bảng 4.2 — chỉ so khớp văn bản, không gọi mô hình
import time
started = time.perf_counter()
table, details = asr_eval.evaluate(data_in,refs,checkpoint,OUT,N_BOOTSTRAP)
print(f'Đã tính {len(details)} video trong {time.perf_counter()-started:.1f} giây.')
try:
    import importlib.metadata
    (OUT/'jiwer_version.txt').write_text(importlib.metadata.version('jiwer'),encoding='utf-8')
except importlib.metadata.PackageNotFoundError:
    pass
''')
code('''# 6. Hiện bảng để chép vào báo cáo
from IPython.display import display, Markdown
display(Markdown((OUT/'bang_4_2.md').read_text(encoding='utf-8')))
print('Các file xuất:')
for p in sorted(OUT.iterdir()):
    print(p.name)
''')
md('''## Cách đọc và dùng kết quả

- `bang_4_2_WER_test.csv`: bảng theo đúng các cột cần điền, gồm WER và KTC ở dòng tổng.
- `bang_4_2_so_lieu_goc.csv`: các số N, S, D, I và WER dạng số để kiểm tra/tính tiếp.
- `chi_tiet_112_video.csv`: bản tham chiếu và đầu ra chuẩn hóa, lỗi từng video để phân tích.
- `manifest.json`: nguồn dữ liệu, hash tham chiếu, quy tắc chuẩn hóa và cách tính KTC.

**S / D / I (%)** lần lượt là tỷ lệ thay thế/xóa/chèn, cùng chia cho số âm tiết tham chiếu. Tổng ba tỷ lệ bằng WER trước khi làm tròn.

**Câu ảo giác bị loại** đếm các phần văn bản trong `dropped_hallucinations` mà quy tắc lọc của pipeline đã gắn cờ và loại. Đây chưa phải số câu được người nghe xác nhận là ảo giác; nếu cache thiếu trường log thì ghi “Không có log”, không điền 0 thay thế.

Tham chiếu phải được nhóm nghe và duyệt. Notebook không tự xác nhận chất lượng nhãn; nếu tham chiếu là nháp ASR chưa sửa, kết quả chỉ phản ánh mức khớp với nháp đó.
''')
code('''# 7. Đóng ZIP và tạo liên kết tải
destination = Path('/kaggle/working/bang_4_2_ket_qua.zip')
with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(OUT.iterdir()):
        if path.is_file():archive.write(path,path.name)
from IPython.display import FileLink
previous = Path.cwd()
try:
    os.chdir('/kaggle/working')
    display(FileLink(destination.name))
    display(FileLink('bang_4_2/bang_4_2_WER_test.csv'))
finally:
    os.chdir(previous)
print('Nếu link không tải: vào Output > /kaggle/working > bang_4_2_ket_qua.zip để tải trực tiếp.')
''')
for i,c in enumerate(cells):c['id']=f'wer42-{i:02d}'
n=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',name='python3',language='python'),language_info=dict(name='python',version='3.11')),cells=cells)
out=Path('table42_notebook_output');out.mkdir(exist_ok=True)
(out/'Kaggle_Bang_4_2_WER_112_Test.ipynb').write_text(json.dumps(n,ensure_ascii=False,indent=1),encoding='utf-8')
(out/'HUONG_DAN.txt').write_text('BẢNG 4.2 — CHỈ TÍNH WER TỪ CACHE\nKaggle: CPU, bật Internet để cài jiwer; không cần token.\nAdd Input: kltn-data; kltn-annotations có ref_transcripts.csv; checkpoint bảng 4.1 (ZIP hoặc thư mục đã giải nén).\nChạy tuần tự các ô, tải bang_4_2_ket_qua.zip sau khi xong.\nKhông chạy mô hình. Chấm đúng 112 test có lời, 28/chủ đề.\nWER theo âm tiết; tổng lỗi chia tổng âm tiết. KTC 95% bootstrap video theo chủ đề.\nCột ảo giác đếm log bộ lọc, chưa phải xác nhận thủ công. Tham chiếu cần được nghe duyệt.\n',encoding='utf-8-sig')
print('Created notebook:',len(cells),'cells.')
