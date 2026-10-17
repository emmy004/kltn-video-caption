# Định dạng dữ liệu tham chiếu (Ground Truth) — Mục 1.3.5, 3.6.5

Tất cả là file CSV UTF-8 trong `<data_root>/annotations/` (KHÔNG commit lên Git — chứa nội dung
video của người khác). Mở/sửa bằng Excel hoặc Google Sheets đều được (BOM được xử lý tự động).

Tạo file mẫu từ kết quả pipeline:

```bash
python -m src.pipeline --stage annotate --split dev
```

## 1. `ref_transcripts.csv` — transcript tham chiếu (tính WER)

| cột | ý nghĩa |
|---|---|
| video_id | |
| transcript | toàn bộ lời thoại của video, đã sửa lỗi, có dấu câu |

Chỉ video có giọng nói. File mẫu điền sẵn bản nháp của Whisper (`asr.json`) để người gán nhãn sửa.

## 2. `ref_captions.csv` — caption tham chiếu (BLEU, CIDEr, BERTScore)

| cột | ý nghĩa |
|---|---|
| video_id | |
| caption_1 | caption tham chiếu (bắt buộc) |
| caption_2, caption_3, ... | thêm caption tham chiếu khác nếu có (CIDEr tốt hơn khi nhiều tham chiếu) |

Tất cả 200 video. Mỗi người gán nhãn viết một caption độc lập → `caption_1`, `caption_2`.

## 3. `ref_scenes.csv` — mô tả cảnh tham chiếu (đoạn không lời)

| cột | ý nghĩa |
|---|---|
| video_id | |
| start, end | mốc thời gian (giây) của cảnh được mô tả |
| description | câu mô tả ngắn, khách quan |

Ghép với phụ đề mô tả cảnh của hệ thống theo độ chồng lấn thời gian (≥ 50% thời lượng cảnh tham chiếu).
File mẫu liệt kê sẵn các đoạn `non_speech` của video không lời.

## 4. `gap_labels.csv` — nhãn khoảng lặng (bộ quyết định mô tả bổ sung)

| cột | ý nghĩa |
|---|---|
| video_id, segment_idx, start, end | khoảng lặng (do pipeline xuất ra, không sửa) |
| speech_context | lời thoại liền trước + liền sau (để người gán nhãn tham khảo) |
| visual | mô tả hình ảnh Vi (tham khảo; nên xem video gốc) |
| label_a | người gán nhãn A: 1 = cần mô tả, 0 = không cần |
| label_b | người gán nhãn B, gán ĐỘC LẬP với A |
| gold | nhãn cuối sau khi thống nhất chỗ bất đồng (để trống = lấy label_a khi A, B trùng nhau) |

Cohen's kappa tính từ `label_a`, `label_b`. Precision/Recall/F1 tính với `gold`.

## 5. `corrections_review.csv` — kiểm tra thủ công các từ đã sửa

| cột | ý nghĩa |
|---|---|
| video_id, segment_idx, original, corrected | lấy từ trường `corrections` của variant `corr_visual` |
| transcript, visual | ngữ cảnh để đánh giá |
| verdict | `correct` (sửa đúng) / `wrong` (sửa sai) / `unsure` |
