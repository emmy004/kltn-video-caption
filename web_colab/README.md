# Web Colab cho KLTN

Notebook Kaggle T4 x2: `colab/Xu_ly_video_tren_Kaggle.ipynb`. Hướng dẫn Input, nạp model một lần và mở web: `colab/HUONG_DAN_KAGGLE.md`. Hai notebook dùng chung frontend/backend; backend nhận pipeline từ notebook, không tự chọn GPU.

API `/api/tinh-trang` báo model đã sẵn sàng. Giao diện hiển thị xem trước video, tổng thời gian xử lý, thời gian mỗi bước và hàng đợi; các số đo được giữ trong JSON tải về. Bộ đếm chờ trên trình duyệt là số đo riêng gồm cả tải lên và mạng.

Frontend: `frontend/index.html`, `style.css`, `app.js`. Backend: `backend/`.
Backend nhận pipeline qua `create_app(pipeline, work_dir)`; model không được nạp trong tầng HTTP.

Dùng `colab/Xu_ly_video_tren_Colab.ipynb`, chạy đến ô Web cuối. Ô này tải source từ GitHub nếu chưa có, nối ba model và in URL Cloudflare. Không cần chạy web local cũ. Xem `colab/HUONG_DAN_XU_LY_100S.md` để chạy bằng trình duyệt, CMD hoặc cell thủ công.

API: POST `/api/video` (multipart video) → GET `/api/video/{ma}` → GET `/api/video/{ma}/tep/json` hoặc `/tep/srt`.

Giao diện mới cấp mã bằng POST `/api/video/khoi-tao`, upload bằng POST `/api/video?ma=...`, hủy bằng POST `/api/video/{ma}/huy`. `yeu_cau_huy` là đang chờ pipeline thoát; `da_huy` là đã hủy. Callback `kiem_tra_huy` của pipeline Kaggle kiểm tra giữa các bước sinh; backend vẫn hỗ trợ pipeline cũ tại mốc báo tiến độ. Model được giữ để chạy video tiếp theo. Chỉ job `hoan_thanh` tải được JSON/SRT.
Job GPU được xử lý lần lượt. Giới hạn upload 150 MiB, video ≤60 giây. Link tunnel công khai dành cho demo, dừng runtime khi xong. Mục tiêu xử lý 100 giây cần đo thực tế, không bao gồm mạng/hàng đợi/khởi động.

Kiểm thử kết nối: `python -m unittest discover -s tests -p test_web_colab.py -v`. Test dùng pipeline giả, không xác minh chất lượng hoặc tốc độ GPU.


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

## Số đo trên bản Kaggle

Notebook Kaggle bổ sung báo cáo `hieu_nang` vào kết quả. Web hiển thị phần “Chi tiết hiệu năng” khi có báo cáo: tốc độ sinh Vistral, thời gian từng lượt gọi, VRAM từng GPU và RAM của Python/Vistral. JSON tải xuống giữ cả mẫu chi tiết và cấu hình GPU. Bản Colab chưa có báo cáo vẫn dùng được giao diện này.

Hướng dẫn cách đọc và so hai cấu hình GPU: [HUONG_DAN_KAGGLE.md](../colab/HUONG_DAN_KAGGLE.md#đọc-số-đo-hiệu-năng).
