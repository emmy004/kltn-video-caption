# Hệ thống tự động tạo phụ đề và chú thích mô tả cho video ngắn tiếng Việt

Khóa luận tốt nghiệp — Khoa CNTT, ĐH Công nghiệp TP.HCM
GVHD: TS. Lê Thị Vĩnh Thanh · SV: Trần Huỳnh Sỹ Đạt (22693681), Cao Hưng Long (22678621)

Pipeline: phân đoạn (VAD + chuyển cảnh) → Whisper-large-v3 (đoạn có giọng nói) →
InternVideo2-Chat (mọi đoạn) → Prompt Fusion với Vistral-7B-Chat → phụ đề SRT, caption, hashtag.

## Cấu trúc

```
configs/default.yaml     tham số toàn hệ thống (ngưỡng, mô hình, đường dẫn)
data/                    metadata.csv, splits/{dev,test}.txt (video KHÔNG commit)
src/
  common/                schema dữ liệu, đọc/ghi cache JSON, nạp config
  data/                  kiểm tra metadata, chia dev/test, làm mờ, tách âm thanh, lấy khung hình
  segmentation/          VAD, chuyển cảnh, hợp nhất ranh giới (merge.py — đóng góp chính)
  asr/                   Whisper (faster-whisper), chuẩn hóa transcript
  visual/                InternVideo2-Chat (+ MockVisual)
  fusion/                mẫu prompt, Vistral (+ MockLLM), các cấu hình thí nghiệm
  gate/                  bộ quyết định mô tả khoảng lặng: BGE-M3 và LLM
  postprocess/           parse JSON + thử lại, ghi và kiểm tra SRT
  eval/                  WER, BLEU, CIDEr, BERTScore, P/R/F1, Cohen's kappa
  pipeline.py            chạy từng bước trên cả split
api/                     REST API demo (FastAPI)
notebooks/run_colab.ipynb  chạy các bước GPU trên Colab
tests/                   pytest
```

## Chạy ở đâu

| Bước | Máy cá nhân (GTX 1660 Ti) | Kaggle / Colab |
|---|---|---|
| check, split, prep, segment, frames | ✓ | |
| asr (faster-whisper int8) | ✓ | ✓ |
| visual (InternVideo2-Chat) | `--mock` | ✓ |
| fusion (Vistral-7B-Chat) | `--mock` | ✓ |
| export, eval, demo | ✓ | |

## Cài đặt

Máy cá nhân: xem [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md).
Kaggle (chạy InternVideo2 + Vistral): xem [docs/KAGGLE.md](docs/KAGGLE.md) và `notebooks/kaggle_run.ipynb`.
Chạy thử nhanh trên vài video bất kỳ: `python -m src.tools.quickstart --help`.

## Chạy

Thứ tự chạy (cột bên phải là nơi chạy; cache trong `data/cache/` đồng bộ qua Drive):

```bash
python -m src.pipeline --stage check                              # máy cá nhân
python -m src.pipeline --stage split                              # máy cá nhân
python -m src.pipeline --stage prep    --split dev                # máy cá nhân: làm mờ + tách âm thanh
python -m src.pipeline --stage segment --split dev                # máy cá nhân: VAD + chuyển cảnh + merge
python -m src.pipeline --stage asr     --split dev                # máy cá nhân (GPU 6GB đủ)
python -m src.pipeline --stage frames  --split dev                # máy cá nhân (ảnh JPG cho gán nhãn)
python -m src.pipeline --stage visual  --split dev                # Kaggle/Colab
python -m src.pipeline --stage gate    --split dev                # máy cá nhân: điểm BGE-M3
python -m src.pipeline --stage fusion  --split dev --variant full # Kaggle/Colab
python -m src.pipeline --stage export  --split dev --variant full # máy cá nhân
python -m src.pipeline --stage annotate --split dev               # máy cá nhân: file mẫu gán nhãn
python -m src.pipeline --stage eval    --split dev --bertscore    # máy cá nhân: bảng Chương 4
pytest -q
```

## Đánh giá (Chương 4)

1. Chạy `fusion` cho các variant cần so sánh: `ablation_t`, `ablation_v`, `ablation_tv`, `gate_always`,
   `gate_similarity`, `gate_llm`, `corr_raw`, `corr_text`, `corr_visual`, `full`.
2. `--stage annotate` xuất file mẫu vào `data/annotations/` (không ghi đè file đã có).
   Hai người gán nhãn điền theo [docs/ANNOTATION.md](docs/ANNOTATION.md).
3. `--stage eval --split dev` → `data/results/dev/report.md`: dùng bảng **dò ngưỡng** để chọn `d_min`, `θ`,
   ghi vào `configs/default.yaml`.
4. Chạy lại `fusion` + `eval` trên `--split test` **một lần** → bảng chính thức cho báo cáo.

| Bảng | Mục báo cáo | Cần |
|---|---|---|
| Thống kê dữ liệu & phân đoạn | 4.2 | cache segments |
| WER Whisper (theo chủ đề) | 4.3 | ref_transcripts.csv |
| WER trước/sau hiệu chỉnh + số từ sửa | 4.5 | ref_transcripts.csv, corr_*, corrections_review.csv |
| Ablation caption (BLEU-1/4, CIDEr, BERTScore) | 4.4 | ref_captions.csv, ablation_*, full |
| Phụ đề mô tả cảnh | 4.4 | ref_scenes.csv |
| Bộ quyết định khoảng lặng (P/R/F1, kappa) | 4.5 | gap_labels.csv, gate_*, full |
| Dò ngưỡng d_min, θ | 3.3.4 (chỉ dev) | gap_labels.csv, gate.json |
| Thời gian xử lý | 4.1 / 5.3 | cache elapsed_sec |

`per_video.csv`: WER, caption, hashtag từng video — dùng chọn ví dụ cho phân tích lỗi (4.7).

Thêm `--mock` cho `visual`, `gate`, `fusion` để thử luồng mà không cần mô hình lớn.
Mỗi bước ghi `data/cache/<video_id>/<bước>.json` và bỏ qua video đã có cache (thêm `--force` để chạy lại).
Các thí nghiệm chỉ chạy lại bước `fusion` với `--variant` khác nhau (xem `src/fusion/configs.py`);
`full` và `gate_similarity` cần bước `gate` chạy trước, các variant ablation/corr thì không.

## Quy ước

- Tập **test chỉ chạy một lần** ở cuối; mọi tham số (`d_min`, `theta`, few-shot, ngôn ngữ mô tả) chọn trên **dev**.
- WER/BLEU/CIDEr tính theo **âm tiết** sau `normalize_for_wer`.
- Không commit video, âm thanh, khung hình, API key.

## Tiến độ hiện thực

- [x] Khung repo, schema, cache, config, CLI
- [x] Chuẩn hóa transcript, SRT, parse JSON + retry, đánh dấu khoảng lặng, mẫu prompt, cấu hình thí nghiệm
- [x] VAD (Silero), chuyển cảnh (PySceneDetect), hợp nhất ranh giới merge.py + test
- [x] InternVideo2-Chat-8B-InternLM2.5 (theo notebook đã chạy trên Kaggle T4, NF4 4-bit)
- [x] collect/validate (ffprobe), làm mờ khuôn mặt (YuNet), trích khung
- [x] Whisper large-v3 (faster-whisper int8_float16, đã chạy trên GTX 1660 Ti)
- [x] Prompt Fusion (src/fusion/run.py), cổng similarity/LLM, stage visual/gate/fusion/export
- [x] Chạy thử đầu-cuối trên video tổng hợp (visual/fusion bằng mock)
- [ ] Chạy thật InternVideo2 + Vistral trên Kaggle/Colab
- [x] Xuất file mẫu gán nhãn, script eval tổng hợp 8 bảng Chương 4 (đã chạy thử trên dữ liệu tổng hợp)
- [ ] Chạy BERTScore thật (tải xlm-roberta-large ~2GB lần đầu)
- [ ] API worker, giao diện
