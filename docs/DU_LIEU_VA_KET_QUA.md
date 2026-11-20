# Dữ liệu và thực nghiệm hiện tại

Mã nguồn, notebook và các kết quả dạng CSV/JSON được quản lý trong Git. Video, audio, trọng số mô hình, ZIP checkpoint và thư mục data/annotations bị loại khỏi Git theo .gitignore của dự án.

## Dữ liệu ngoài Git

- Thư mục dữ liệu Drive: https://drive.google.com/drive/folders/1LPH5rh8dB9iZXEl14nDe-4-tvP6UQWUK
- Annotations CSV: https://drive.google.com/drive/folders/11AUTbgopIbWcKtZQqh1Vamr8SabRVXcP
- Adapter Whisper LoRA: https://drive.google.com/file/d/1BzkEltn4sQkikU0TnkB3Vnukg6XwqgY1/view
- Mã nguồn trên Drive: https://drive.google.com/drive/folders/1_do6s52FB4ambqr2YgvvwrmhUGswnrIG

Các liên kết Drive yêu cầu quyền truy cập tương ứng. Repo không cấp quyền tự động cho các dữ liệu này.

## Các notebook chính

- notebooks/Whisper_LoRA_140/Kaggle_Whisper_LoRA_140_Dev_Test.ipynb: nhận dạng 28 dev và 112 test có lời bằng Whisper-large-v3 + LoRA; 7 batch, mỗi batch 20 video.
- notebooks/Bang_4_2_WER/Kaggle_Bang_4_2_WER_LoRA_112_Test.ipynb: tính WER từ checkpoint LoRA, không chạy lại ASR.
- notebooks/Bang_4_5_Caption/Kaggle_Bang_4_5_Caption_C1_C2_C3.ipynb: thí nghiệm caption ba cấu hình.
- notebooks/Dev_ cấu hình/Kaggle_Chot_Cau_Hinh_40_Dev.ipynb: lựa chọn cấu hình trên dev. Prompt và đầu ra cũ đã giải nén trong Prompt_cu_de_xem.

## Trạng thái LoRA và kết quả

Kết quả ASR LoRA hiện có đủ 28 dev và 112 test. Theo tham chiếu hiện tại và quy tắc chuẩn hóa của Bảng 4.2, WER test là 14,19%, KTC 95% [11,66%; 17,40%]. Kết quả chi tiết và dấu vết tham chiếu nằm trong notebooks/Bang_4_2_WER/WER_LoRA_bang_4_2.

Lượt ASR LoRA dùng cửa sổ 25 giây không chồng lấp. Đầu ra này chưa thay thế cache asr.json của pipeline phân đoạn và chưa được tích hợp vào các kết quả caption cũ. Không diễn giải Bảng 4.4 hiện có là kết quả caption dùng LoRA.

Notebook Kaggle chạy trong môi trường riêng. Để tính WER trên máy, cài jiwer bằng python -m pip install jiwer; các đường dẫn Windows trong script cần được điều chỉnh nếu dùng máy khác. Không cần tải lại mô hình khi chỉ tính WER.
