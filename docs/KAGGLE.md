# Chạy pipeline trên Kaggle

Notebook: [`notebooks/kaggle_run.ipynb`](../notebooks/kaggle_run.ipynb). Chạy pipeline (kể cả
InternVideo2-Chat và Vistral-7B-Chat) cho các video trong `splits/dev.txt` hoặc `splits/test.txt`,
in thống kê ra màn hình và đóng gói `ket_qua_<split>_phase<N>.zip`.

Làm một lần: bước 1–4. Mỗi lần chạy: bước 5–6.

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

## 4. Đưa dữ liệu lên Kaggle (làm một lần)

1. Tải 200 video về máy bằng `notebooks/download_videos.ipynb` (lưu ở `data/raw_videos/`).
2. Tạo trên máy một thư mục `kltn-data` gồm (chép, không di chuyển):

   ```
   kltn-data/
     raw_videos/v001.mp4 … v200.mp4
     metadata.csv          (từ data/metadata.csv)
     splits/dev.txt, splits/test.txt   (từ data/splits/)
   ```
3. Kaggle → **Datasets** → **New Dataset** → kéo thả thư mục `kltn-data`, đặt tên `kltn-data`,
   để **Private** → **Create**. Video là của các kênh YouTube: không để Public, không chia sẻ dataset.

## 5. Mở notebook và cấu hình

1. Kaggle → **Code** → **New Notebook** → **File** → **Import Notebook** → chọn
   `D:\kltn-video-caption
otebooks\kaggle_run.ipynb` (notebook được sinh từ `notebooks/make_kaggle_nb.py`).
2. Panel phải:
   - **Session options → Accelerator**: **GPU T4** (x1 hoặc x2)
   - **Session options → Internet**: **On**
   - **Add Input** → tab *Your Datasets* → chọn `kltn-data`
3. Menu **Add-ons → Secrets → Add Secret**:
   - Label `GITHUB_TOKEN`, Value: token ở bước 2
   - Label `HF_TOKEN`, Value: token ở bước 3

   Tích chọn cả hai cho notebook này.
4. Ô "THIẾT LẬP": `SPLIT = "dev"`, `PHASE = 1`. Muốn thử nhanh trước thì đặt `LIMIT = 3`.
   Đường dẫn dataset được tự tìm, không cần sửa.

## 6. Chạy

Chạy dài (cả tập dev) thì dùng **Save Version → Save & Run All (Commit)**: chạy nền tới 12 giờ, tắt trình duyệt
vẫn chạy; kết quả ở tab **Output** của phiên bản. Phiên tương tác (Edit, Run All) bị ngắt là mất hết
`/kaggle/working`. `MAX_HOURS` (mặc định 11) dừng bắt đầu cấu hình mới để kịp đóng gói kết quả.

**Phase 1** (Kaggle): prep → segment → asr → visual, rồi fusion các cấu hình `ablation_tv`, `ablation_t`,
`ablation_v`, `corr_raw`, `corr_text`, `gate_llm`. `gate_always` và `corr_visual` giống hệt `ablation_tv`
nên được chép từ kết quả đó, không chạy lại. Tải `ket_qua_dev_phase1.zip`, giải nén vào
`D:\kltn-video-caption\data\ket_qua_dev_phase1`.

**Gate** (máy cá nhân, BGE-M3):

```
python -m src.pipeline --stage gate --split dev --config <config trỏ tới data/ket_qua_dev_phase1>
```

**Phase 2** (Kaggle): tạo dataset riêng tư `kltn-cache-dev` chứa thư mục `cache/` (đã có `gate.json`),
thêm vào notebook cùng `kltn-data`, đặt `PHASE = 2`, chạy. Notebook chạy `full` (hệ thống đầy đủ) và chép
thành `gate_similarity`. Tải `ket_qua_dev_phase2.zip`.

Ô "TỐC ĐỘ VÀ LỖI" in số giây, số token sinh, token/giây và số lượt chạm `max_new_tokens` của mỗi cấu hình
để ước lượng thời gian cho tập test.

## Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `Clone thất bại` | Token sai, hết hạn, hoặc không cấp quyền cho repo `kltn-video-caption` |
| `401` / `403` khi tải Vistral | Chưa đồng ý điều khoản trên Hugging Face hoặc chưa thêm `HF_TOKEN` |
| `Không thấy dataset có metadata.csv` | Chưa Add Input dataset `kltn-data`, hoặc thiếu `metadata.csv` / `raw_videos/` |
| `PHASE 2 cần gate.json` | Chưa chạy bước gate trên máy, hoặc chưa thêm dataset `cache/` |
| `CUDA out of memory` ở bước visual | Giảm `visual.num_frames` trong `configs/default.yaml` (8 → 4), push lại, chạy lại |
| Lỗi `cache_position` | Phiên bản `transformers` bị đổi; chạy lại ô cài thư viện rồi Run All |
| GPU không có / Internet bị tắt | Chưa xác minh số điện thoại Kaggle |

Gặp lỗi khác: chụp màn hình phần log in ra (đã che token) để xử lý.
