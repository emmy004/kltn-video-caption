# Cập nhật sau lỗi RAM/VRAM — đọc trước hướng dẫn cũ

Notebook mới không giữ ba model trên GPU. Mỗi video nạp Whisper CT2 FP16 → giải phóng → InternVideo NF4 → giải phóng → Vistral → giải phóng. Không dùng bản vá chuyển Whisper sang CPU FP32. Link web có thể mở sớm, nhưng video đầu vẫn cần chờ nạp từng model. Số đo mỗi bước bao gồm nạp, không xác nhận dưới 100 giây.

Ô chuẩn bị trọng số tự lưu từng model vào `MyDrive/KLTN_Resources/model_cache/`, có manifest kích thước để nhận diện bản sao đầy đủ. Phiên sau vẫn chạy các ô đầu để cài thư viện, gắn Drive và khôi phục cache; không tải Hugging Face lại nếu cache hợp lệ.

**Cần khoảng 27 GB Drive trống** cho Whisper CT2, InternVideo gốc và Vistral, chưa kể adapter/file khác. Drive miễn phí 15 GB có thể không đủ. Không bật chạy toàn bộ nếu bạn chưa có đủ dung lượng. Lưu NF4 InternVideo trực tiếp chưa được triển khai/kiểm chứng, nên cache InternVideo vẫn khoảng 19,4 GB. Cache kích thước không thay thế kiểm chứng hash.

Runtime đã bị xóa thì dữ liệu trong đó không thể sao lưu lại. Cần chờ được cấp GPU mới để chạy lại; sửa notebook không phục hồi quota GPU. Tải notebook mới, không cần dán các cell vá của phiên cũ.

Các hướng dẫn bên dưới về giữ sẵn ba model đã bị thay thế bởi chế độ tuần tự ở trên. Cách upload ZIP source web, mở link, CLI và tải kết quả không đổi.

---

# Chạy notebook mục tiêu 100 giây

Dùng `kltn-video-caption/colab/Xu_ly_video_tren_Colab.ipynb`. Bản trong `D:/KLTN/goi_colab` là bản khác, không sửa lần này.

## Web không cần CMD

1. Colab → File → Upload notebook → chọn file trên.
2. Runtime → Change runtime type → GPU T4. Thêm HF_TOKEN trong Secrets và cho notebook quyền truy cập.
3. Chạy lần lượt ô 1–7, gắn Drive khi yêu cầu. Cần adapter CV27 hoặc Whisper CT2 FP16 có sẵn; xem thông báo nếu thiếu trọng số. Chuẩn bị lần đầu có thể lâu.
4. Chạy ô 8 Web, chờ model nạp xong và lấy link HTTPS trycloudflare được in ra.
5. Mở link bằng Chrome, chọn video có audio ≤60 giây / 150 MiB → xử lý → xem kết quả → tải SRT/JSON hoặc sao chép tiêu đề và hashtag.

Web chạy ngay trên Colab, không cần chay_web.py hoặc mở cổng router. Giữ runtime còn hoạt động. Link đổi khi tạo tunnel mới; ai có link có thể gửi video. Dừng runtime sau demo. Sửa cấu hình/model thì khởi động lại runtime rồi chạy từ đầu, tránh giữ instance cũ hoặc trùng cổng.

## CMD Windows

Sau khi ô Web đã chạy:

```cmd
cd /d D:\KLTN\kltn-video-caption
python colab\goi_web_colab.py --url "https://THAY-LINK.trycloudflare.com" --video "D:\KLTN\kltn-data\raw_videos\v022.mp4" --out "D:\KLTN\ket_qua_v022"
```

Thay link thật. CLI chỉ cần Python chuẩn, không cần CUDA/model trên Windows. Upload → chờ → tải ket_qua.json và phu_de.srt về --out. --wait 900 là thời gian chờ cả hàng đợi/mạng, không phải mục tiêu xử lý. Không chạy python notebook.ipynb. CLI colab.suy_luan_video cũ thuộc nhánh khác.

## Chạy tay trong Colab

Sau ô 7, thêm code cell và upload một video ≤60 giây có audio:

```python
from google.colab import files  # Hộp chọn tệp.
uploaded = files.upload()  # Upload một video.
video_path = Path(next(iter(uploaded)))  # Lấy đường dẫn.
if "bo_dieu_phoi" not in globals():  # Dùng lại model nếu đã nạp.
    bo_dieu_phoi = DieuPhoiVideoCaption(MODELS_SSD, LOGS_DIR)  # Nạp model.
out_dir = OUTPUT_DIR / video_path.stem  # Thư mục kết quả.
result = bo_dieu_phoi.xu_ly(video_path, out_dir, print)  # Chạy và in tiến độ.
print(json.dumps(result, ensure_ascii=False, indent=2))  # Xem kết quả.
files.download(str(out_dir / "ket_qua.json"))  # Tải JSON.
files.download(str(out_dir / "phu_de.srt"))  # Tải SRT.
```

Không chạy cell thủ công đồng thời với job Web. Nhánh này không qua kiểm tra upload của Web.

## Luồng và biến

- ffmpeg chuyển audio mono 16 kHz; Silero VAD tìm tiếng nói; PySceneDetect tìm cảnh.
- Whisper CT2 FP16 beam=2 chỉ chạy khi có lời, sinh transcript và timestamp.
- InternVideo lấy mẫu tối đa 4 đoạn có lời / 7 cảnh không lời; mỗi đoạn 8 frame, làm mờ mặt YuNet; sinh mô tả tiếng Anh 2–4 câu. Có thể bỏ sót cảnh; JSON ghi khoảng đã quan sát.
- Vistral sửa ASR theo lô 12 câu, kiểm tra giữ nghĩa; dịch cảnh; phân loại bằng từ khóa; áp dụng hướng dẫn 4 chủ đề và ví dụ để sinh tiêu đề 1–2 câu, 5–8 hashtag. Phân loại có thể sai. Không dùng caption vừa sinh làm bằng chứng lọc hashtag.
- Có lời: SRT là lời thoại. Không lời: SRT mô tả cảnh đã chọn. Web và CLI dùng chung backend.
- MUC_TIEU_GIAY=100: chỉ tiêu đánh giá, không timeout ép dừng. Xem thoi_gian.dat_muc_tieu_duoi_100s trong JSON.
- INTERNVIDEO_MAX_TOKENS=256: giới hạn token sinh, tăng có thể chậm hơn.
- VISTRAL_GPU_LAYERS=8: chia VRAM với model khác; phần CPU có thể chậm. Chỉ tăng khi bộ nhớ đủ rồi restart và đo lại. Không bảo đảm vừa T4.
- VISTRAL_CONTEXT=4096: cả prompt và đầu ra. Input quá dài có thể bị từ chối; cần chia lô/tóm tắt có kiểm soát hoặc tăng context sau kiểm tra VRAM. Không cắt transcript âm thầm.
- KHOA_GPU: Web chạy lần lượt job để tránh tranh GPU.

## Đánh giá

Phiên sửa này chưa chạy GPU, chưa xác nhận đạt 100 giây. Sau khi nạp model, đo video thật đủ 4 chủ đề, có lời/không lời, gồm video gần 60 giây. Đọc thời gian từng bước và đối chiếu nội dung video. Số đo xu_ly không gồm upload, hàng đợi, khởi động, download và ghi file cuối. Nguồn từng ví dụ few-shot cần đối chiếu dev/ref_captions trước khi dùng làm bằng chứng nghiên cứu.


## Source frontend/backend đã tách

- `web_colab/frontend/index.html`: cấu trúc giao diện.
- `web_colab/frontend/style.css`: giao diện và màu sắc.
- `web_colab/frontend/app.js`: upload, theo dõi job, hiển thị và tải kết quả.
- `web_colab/backend/`: FastAPI nhận upload, kiểm tra video, tuần tự hóa GPU, trả trạng thái và file.
- Ô cuối notebook: nối `DieuPhoiVideoCaption` vào `create_app`, mở server và tunnel.

Notebook tải các file source từ GitHub KLTN vào `/content/web_colab` nếu chưa có. Không mã hóa hoặc nhúng gói source. Muốn lấy phiên bản mới khi runtime đã có source cũ, dùng runtime mới hoặc cập nhật thư mục source trước khi chạy. Web local `ung_dung/` cũ là nhánh khác, không cần chạy khi dùng bản này.


Cấu trúc mở rộng backend:

```text
web_colab/
  frontend/           # index.html, style.css, app.js
  backend/
    __init__.py       # Xuất create_app, giữ import Colab tương thích
    app.py            # Ghép ứng dụng, router và frontend
    routes.py         # Endpoint upload / trạng thái / tải file
    jobs.py           # Kho công việc, khóa GPU, gọi pipeline
    requirements.txt  # Thư viện backend
```

Thêm endpoint video ở `backend/routes.py`; thêm nghiệp vụ xử lý job ở `backend/jobs.py`. Chức năng mới như tài khoản hoặc lịch sử có thể tạo module/router riêng rồi đăng ký bằng `app.include_router(...)` trong `backend/app.py`. Frontend chỉ gọi API, không chứa code model. Nếu thêm module backend, bổ sung đường dẫn vào danh sách tải source ở ô Web Colab. Khi chuyển từ cấu trúc cũ, dùng runtime mới để tránh cache module `backend.py` cũ.


## Nếu GitHub báo 404 khi tải source web

Nếu repo không cho tải công khai, ô Web sẽ mở hộp chọn tệp. Upload `colab/web_colab_source.zip` từ máy cá nhân, không cần đưa ZIP này lên Drive. ZIP chỉ chứa source HTML/CSS/JS/Python, không có model/token. Không cần chạy lại các ô model. Với notebook cũ, chạy nội dung `colab/khoi_phuc_source_web.txt` trong một cell mới rồi chạy lại ô Web cuối.
