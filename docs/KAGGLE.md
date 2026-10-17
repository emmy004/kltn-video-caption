# Chạy pipeline trên Kaggle

Notebook: [`notebooks/kaggle_run.ipynb`](../notebooks/kaggle_run.ipynb). Chạy toàn bộ pipeline (kể cả
InternVideo2-Chat và Vistral-7B-Chat) trên vài video, in kết quả ra màn hình và đóng gói `ket_qua.zip`.

Làm một lần: bước 1–3. Mỗi lần chạy: bước 4–6.

## 1. Tài khoản Kaggle

- Đăng ký tại kaggle.com và **xác minh số điện thoại** (Settings → Phone verification). Chưa xác minh thì
  không bật được GPU và Internet cho notebook.
- Kaggle cho khoảng 30 giờ GPU mỗi tuần.

## 2. Token GitHub (repo đang để riêng tư)

1. github.com → ảnh đại diện → **Settings** → **Developer settings** → **Personal access tokens** →
   **Fine-grained tokens** → **Generate new token**.
2. Điền:
   - Token name: `kaggle-kltn`
   - Expiration: 60 ngày (đủ đến khi bảo vệ)
   - Repository access: **Only select repositories** → `kltn-video-caption`
   - Permissions → Repository permissions → **Contents: Read-only** (chỉ cần đọc)
3. **Generate token**, sao chép chuỗi `github_pat_...` (chỉ hiện một lần).

Token này chỉ đọc được đúng repo này. Không dán token vào code hay gửi qua chat.

## 3. Token Hugging Face (nếu cần)

Vistral-7B-Chat có thể yêu cầu đồng ý điều khoản trước khi tải:

1. Đăng ký huggingface.co, mở trang `huggingface.co/Viet-Mistral/Vistral-7B-Chat`. Nếu có nút
   *Agree and access repository* thì tự đọc điều khoản và bấm đồng ý.
2. Ảnh đại diện → **Settings** → **Access Tokens** → **Create new token** → loại **Read** → sao chép `hf_...`.

Nếu trang mô hình không yêu cầu gì, có thể bỏ qua bước này.

## 4. Đưa video lên Kaggle

1. Kaggle → **Datasets** → **New Dataset**.
2. Kéo thả 3–5 file `.mp4`. Tên file nên không dấu, không khoảng trắng; tên dạng `v0001.mp4` sẽ được giữ làm mã video.
3. Tùy chọn: thêm `meta.csv` để có chủ đề và `has_speech` đúng:

   ```
   filename,topic,has_speech
   v0001.mp4,am_thuc,1
   v0042.mp4,du_lich,0
   ```
4. Đặt tên dataset, ví dụ `kltn-video-thu`, để **Private** → **Create**.

## 5. Mở notebook và cấu hình

1. Kaggle → **Code** → **New Notebook** → **File** → **Import Notebook** → chọn
   `D:\kltn-video-caption\notebooks\kaggle_run.ipynb`.
2. Panel phải:
   - **Session options → Accelerator**: **GPU T4 x2**
   - **Session options → Internet**: **On**
   - **Add Input** → tab *Your Datasets* → chọn dataset ở bước 4
3. Menu **Add-ons → Secrets → Add Secret**:
   - Label `GITHUB_TOKEN`, Value: token ở bước 2
   - Label `HF_TOKEN`, Value: token ở bước 3 (nếu có)

   Tích chọn cả hai cho notebook này.
4. Ô "THIẾT LẬP": sửa `DATASET_DIR` thành đường dẫn dataset (bấm vào dataset ở panel phải → copy path,
   thường là `/kaggle/input/kltn-video-thu`).

## 6. Chạy

**Run All**. Thời gian ước tính cho 5 video ngắn: cài thư viện vài phút, tải mô hình lần đầu
(InternVideo2 ~18GB, Vistral ~15GB) 10–20 phút, chạy pipeline thêm 10–20 phút.

Kết quả:
- In ngay trong notebook: từng đoạn với transcript Whisper, mô tả hình ảnh, phụ đề của từng cấu hình,
  caption và hashtag.
- Tab **Output** → tải `ket_qua.zip`, giải nén vào `D:\kltn-video-caption\data\` để xem trên máy và
  chạy `--stage annotate` / `--stage eval`.

## Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `Clone thất bại` | Token sai, hết hạn, hoặc không cấp quyền cho repo `kltn-video-caption` |
| `401` / `403` khi tải Vistral | Chưa đồng ý điều khoản trên Hugging Face hoặc chưa thêm `HF_TOKEN` |
| `Không tìm thấy file .mp4` | `DATASET_DIR` sai đường dẫn |
| `CUDA out of memory` ở bước visual | Giảm `visual.num_frames` trong `configs/default.yaml` (8 → 4), push lại, chạy lại |
| Lỗi `cache_position` | Phiên bản `transformers` bị đổi; chạy lại ô cài thư viện rồi Run All |
| GPU không có / Internet bị tắt | Chưa xác minh số điện thoại Kaggle |

Gặp lỗi khác: chụp màn hình phần log in ra (đã che token) để xử lý.
