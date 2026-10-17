# Cài môi trường trên máy cá nhân (Windows 11, GTX 1660 Ti 6GB)

Máy hiện CHƯA có Python, Git, FFmpeg. Mở PowerShell và chạy lần lượt:

## 1. Cài công cụ

```powershell
winget install -e --id Python.Python.3.11
winget install -e --id Git.Git
winget install -e --id Gyan.FFmpeg
```

Đóng và mở lại PowerShell, kiểm tra:

```powershell
python --version   # Python 3.11.x
git --version
ffmpeg -version
```

Nếu `python` vẫn mở Microsoft Store: Settings → Apps → Advanced app settings →
App execution aliases → tắt `python.exe` và `python3.exe`.

## 2. Tạo môi trường ảo

Đặt venv ở thư mục người dùng (đường dẫn ngắn, tránh lỗi đường dẫn quá 260 ký tự khi cài torch
và tránh thư mục bị ảo hóa của ứng dụng):

```powershell
python -m venv $env:USERPROFILE\.venvs\kltn-video-caption
& $env:USERPROFILE\.venvs\kltn-video-caption\Scripts\Activate.ps1
python -m pip install --upgrade pip
cd D:\kltn-video-caption
```

Nếu PowerShell chặn script kích hoạt, gọi trực tiếp
`$env:USERPROFILE\.venvs\kltn-video-caption\Scripts\python.exe` thay cho `python`.

## 3. Cài PyTorch (CUDA 12.1, hỗ trợ GTX 1660 Ti — compute capability 7.5)

```powershell
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 4. Cài các thư viện còn lại

```powershell
pip install -r requirements.txt
pytest -q
```

## 5. Kiểm tra faster-whisper trên GPU

```powershell
python -c "from faster_whisper import WhisperModel; WhisperModel('large-v3', device='cuda', compute_type='int8_float16'); print('OK')"
```

Nếu báo thiếu `cublas64_12.dll` hoặc `cudnn*.dll`: import torch trước khi tạo mô hình
(torch đã kèm các DLL này), hoặc tạm dùng `device: cpu`, `compute_type: int8` trong
`configs/default.yaml` (chậm hơn nhưng chạy được).

## Lưu ý về GTX 1660 Ti

- KHÔNG chạy InternVideo2-Chat và Vistral-7B trên máy này (6GB VRAM, không có flash-attention/bf16).
  Dùng `--mock` để thử luồng, chạy thật trên Colab (`notebooks/run_colab.ipynb`).
- Whisper large-v3 int8 ≈ 2–3GB VRAM, BGE-M3 ≈ 1–2GB: chạy được, nhưng chạy LẦN LƯỢT, không cùng lúc.
