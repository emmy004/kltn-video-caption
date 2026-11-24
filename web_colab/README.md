# Web Colab cho KLTN

Frontend: `frontend/index.html`, `style.css`, `app.js`. Backend: `backend.py`.
Backend nhận pipeline qua `create_app(pipeline, work_dir)`; model không được nạp trong tầng HTTP.

Dùng `colab/Xu_ly_video_tren_Colab.ipynb`, chạy đến ô Web cuối. Ô này tải source từ GitHub nếu chưa có, nối ba model và in URL Cloudflare. Không cần chạy web local cũ. Xem `colab/HUONG_DAN_XU_LY_100S.md` để chạy bằng trình duyệt, CMD hoặc cell thủ công.

API: POST `/api/video` (multipart video) → GET `/api/video/{ma}` → GET `/api/video/{ma}/tep/json` hoặc `/tep/srt`.
Job GPU được xử lý lần lượt. Giới hạn upload 150 MiB, video ≤60 giây. Link tunnel công khai dành cho demo, dừng runtime khi xong. Mục tiêu xử lý 100 giây cần đo thực tế, không bao gồm mạng/hàng đợi/khởi động.

Kiểm thử kết nối: `python -m unittest discover -s tests -p test_web_colab.py -v`. Test dùng pipeline giả, không xác minh chất lượng hoặc tốc độ GPU.
