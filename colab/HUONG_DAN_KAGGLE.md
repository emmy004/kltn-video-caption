# Chạy thử trên Kaggle T4 x2

Dùng `Xu_ly_video_tren_Kaggle.ipynb`, không dùng các cell vá của phiên Colab cũ.

## Chuẩn bị Input

Tạo Dataset **private**, thêm các tài nguyên bạn có:

- Không cần ZIP source web. Notebook lấy source trực tiếp từ GitHub private bằng `GITHUB_TOKEN` trong Kaggle Secrets.
- Whisper: ưu tiên thư mục `whisper_ct2_fp16` có `model.bin`, `config.json`, tokenizer và file tiền xử lý. Nếu chưa có thì dùng `whisper_cv27_adapter.zip`; notebook gộp adapter và chuyển CT2 một lần trong phiên.
- InternVideo: có thể thêm thư mục NF4 4,76 GB đã lưu ở Drive. Giữ nguyên `config.json` đã sửa `model_config`, mọi shard safetensors, code Python, tokenizer và `lora_fingerprint.json`. Nếu không thêm model, notebook tải checkpoint gốc và lượng tử hóa khi nạp.
- Vistral: tùy chọn file `ggml-vistral-7B-chat-q4_0.gguf`; nếu thiếu thì tải Hugging Face.

Dataset nên chứa thư mục model đã giải nén, không chỉ một ZIP model. Dataset không tự đồng bộ Google Drive. Nếu có nhiều bản cùng loại, điền `DUONG_DAN_WHISPER`, `DUONG_DAN_INTERNVIDEO`, `DUONG_DAN_VISTRAL`  ở ô 1, ví dụ `Path('/kaggle/input/ten-dataset/whisper_ct2_fp16')`.

## Chạy notebook

1. Import notebook vào Kaggle, bật Internet và Accelerator **T4 x2**. Chỉ hai GPU được kiểm tra thực tế bằng `torch.cuda.device_count()` mới hợp lệ.
2. Trong Secrets thêm `HF_TOKEN` và `GITHUB_TOKEN`, cấp quyền cho notebook. Nếu là chủ repo, dùng fine-grained token chọn riêng repo, quyền **Contents: Read-only**. Nếu là collaborator của repo private thuộc tài khoản cá nhân khác, dùng token **classic** của chính tài khoản bạn, scope **repo**; tài khoản phải đã nhận lời mời collaborator. Scope repo rộng hơn quyền đọc một repo, nên chọn thời hạn ngắn và giữ token trong Secrets. Không dán token vào cell hoặc gửi vào chat. Tài khoản Hugging Face cần quyền truy cập model gốc nếu dùng nhánh tải mới.
3. Add Input Dataset private ở trên.
4. Chạy lần lượt ô 1–7 để chuẩn bị thư viện, đường dẫn, prompt và định nghĩa thuật toán. Đây chưa phải bước nạp ba model GPU.
5. Chạy **ô 8** để nạp và làm nóng model. Chờ báo sẵn sàng, kiểm tra `nvidia-smi`. Nếu lỗi thì dừng tại đó; không mở web với model chưa đầy đủ.
6. Chạy **ô 9** để mở web. Link HTTPS chỉ được in sau khi backend báo sẵn sàng và tunnel trả địa chỉ. Nếu mạng Kaggle chặn tunnel, xem log trong `/kaggle/working/nhat_ky/cloudflare.log`; dùng ô 10 thử trực tiếp trong notebook.
7. Upload video ngắn qua web. Xem trước video, tiêu đề, hashtag, phụ đề và thời gian từng bước. Tải SRT/JSON để lưu kết quả. Mỗi lúc chỉ chạy một video; không dùng ô thử trực tiếp đồng thời với web.
8. Khi xong, chạy ô dừng và kết thúc session. Đây là web demo theo phiên, không phải server luôn hoạt động.

## Phân bố model và thời gian

| Thiết bị | Model | Cách dùng |
|---|---|---|
| GPU 0 | InternVideo NF4 + LoRA | Giữ trong bộ nhớ sau ô 8 |
| GPU 1 | Whisper CT2 FP16 và Vistral GGUF | Giữ trong bộ nhớ sau ô 8 |

Hai GPU có bộ nhớ riêng, không được cộng VRAM để nạp một model tùy ý. Video thứ hai trở đi không nạp lại model trong cùng session. Đổi Accelerator, restart session, thay lớp model hoặc chạy ô dừng thì phải nạp lại.

- `thoi_gian_nap`: nạp và làm nóng một lần trước khi mở web.
- `thoi_gian.xu_ly`: pipeline xử lý video, không gồm upload, hàng đợi và khởi động model.
- `vad_scene`, `whisper`, `internvideo`, `vistral`: thời gian từng giai đoạn.
- `hang_doi`: thời gian job chờ lượt xử lý trên backend.
- Bộ đếm trên trình duyệt gồm tải lên, hàng đợi, xử lý và mạng; không phải tốc độ GPU.

Mục tiêu 100 giây chưa được đo trên Kaggle. Dùng lại model loại bỏ thời gian nạp khỏi từng video nhưng không bảo đảm mọi video đều dưới 100 giây.

## Thuật toán hiện dùng

Âm thanh mono 16 kHz → VAD xác định lời nói → phát hiện chuyển cảnh. Có lời thì Whisper tạo transcript và timestamp. InternVideo lấy 8 frame rải đều trong mỗi đoạn đã chọn, làm mờ mặt rồi sinh mô tả tiếng Anh. Vistral sửa ASR có kiểm tra giữ nghĩa, dịch cảnh và sinh tiêu đề/hashtag theo bốn chủ đề. JSON lưu khoảng hình ảnh đã xem để đối chiếu.

Thị giác vẫn lấy mẫu tối đa 4 đoạn khi có lời và 7 cảnh khi không lời, không phải toàn bộ timeline trong báo cáo KLTN. Bộ quyết định chèn mô tả vào khoảng lặng chưa có trong nhánh demo này. Không dùng số đo WER của cấu hình beam=5 để đại diện cho notebook beam=2.

## Kiểm chứng bản NF4

Loader kiểm tra cấu hình kiến trúc, lỗi thiếu trọng số nền, số lớp 4-bit và đủ 450 tensor LoRA. LoRA dùng dtype trong checkpoint, tránh sai fingerprint do FP32 chuyển thành FP16. Có fingerprint thì đối chiếu trước nạp. Không chỉnh dữ liệu trong Dataset chỉ đọc, không tự thay checkpoint bằng một model khác khi lỗi.

Những kiểm tra đó chưa thay thế đánh giá chất lượng. Cần chạy video thật, kiểm tra nội dung mô tả, tiêu đề, hashtag và phụ đề. Các bài kiểm tra trên máy phát triển chỉ xác minh cấu trúc, tái sử dụng model và API với model giả; không xác nhận hiệu năng GPU hoặc tính đúng toàn bộ trọng số lượng tử hóa.


## Source web private, không cần ZIP

Ô 9 dùng GitHub Contents API để đọc source để lấy Python/HTML/CSS/JS trực tiếp từ một commit của nhánh main. Token chỉ nằm trong header HTTP, không lưu vào notebook, source hoặc URL. Không cần public repository và không cần upload source qua Dataset. Khi thiếu quyền, notebook báo rõ lỗi GitHub thay vì hiện hộp upload của Colab.
