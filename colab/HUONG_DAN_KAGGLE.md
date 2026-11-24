# Chạy thử trên Kaggle T4 x2

Dùng `Xu_ly_video_tren_Kaggle.ipynb`, không dùng các cell vá của phiên Colab cũ.

## Chuẩn bị Input

Tạo Dataset **private**, thêm các tài nguyên bạn có:

- Không cần ZIP source web. Notebook lấy source trực tiếp từ GitHub private bằng `GITHUB_TOKEN` trong Kaggle Secrets.
- Whisper: ưu tiên thư mục `whisper_ct2_fp16` có `model.bin`, `config.json`, tokenizer và file tiền xử lý. Nếu chưa có thì dùng `whisper_cv27_adapter.zip`; notebook gộp adapter và chuyển CT2 một lần trong phiên.
- InternVideo: có thể thêm thư mục NF4 4,76 GB đã lưu ở Drive. Giữ nguyên `config.json` đã sửa `model_config`, mọi shard safetensors, code Python, tokenizer và `lora_fingerprint.json`. Nếu không thêm model, notebook tải checkpoint gốc và lượng tử hóa khi nạp.
- Vistral: tùy chọn file `ggml-vistral-7B-chat-q4_0.gguf`; nếu thiếu thì tải Hugging Face.

Dataset nên chứa thư mục model đã giải nén, không chỉ một ZIP model. Dataset không tự đồng bộ Google Drive. Nếu có nhiều bản cùng loại, điền `DUONG_DAN_WHISPER`, `DUONG_DAN_INTERNVIDEO`, `DUONG_DAN_VISTRAL`  ở ô 1, ví dụ `Path('/kaggle/input/ten-dataset/whisper_ct2_fp16')`.

Adapter Whisper cũng nhận thư mục đã giải nén có `adapter_config.json` và `adapter_model.safetensors`. Nếu Input hiện các file này thay cho ZIP, ở ô 1 điền `DUONG_DAN_ADAPTER_ZIP = Path('/kaggle/input/datasets/trandat0000/whisper-cv27-adapter')`. Tên biến được giữ để tương thích, nhưng nhận cả thư mục lẫn ZIP. Để `None` thì tự tìm; code chép adapter sang ổ tạm trước khi sửa cấu hình, không ghi vào Input. Không gán thư mục LoRA này vào `DUONG_DAN_WHISPER`, vì biến đó dành cho Whisper CT2 đã chuyển đổi.

## Chạy notebook

1. Import notebook vào Kaggle, bật Internet và Accelerator **T4 x2**. Chỉ hai GPU được kiểm tra thực tế bằng `torch.cuda.device_count()` mới hợp lệ.
2. Trong Secrets thêm `HF_TOKEN` và `GITHUB_TOKEN`, cấp quyền cho notebook. Nếu là chủ repo, dùng fine-grained token chọn riêng repo, quyền **Contents: Read-only**. Nếu là collaborator của repo private thuộc tài khoản cá nhân khác, dùng token **classic** của chính tài khoản bạn, scope **repo**; tài khoản phải đã nhận lời mời collaborator. Scope repo rộng hơn quyền đọc một repo, nên chọn thời hạn ngắn và giữ token trong Secrets. Không dán token vào cell hoặc gửi vào chat. Tài khoản Hugging Face cần quyền truy cập model gốc nếu dùng nhánh tải mới.
3. Add Input Dataset private ở trên.
4. Chạy lần lượt ô 1–7 để chuẩn bị thư viện, đường dẫn, prompt và định nghĩa thuật toán. Đây chưa phải bước nạp ba model GPU.
5. Chạy **ô 8** để nạp và làm nóng model. Chờ báo sẵn sàng, kiểm tra `nvidia-smi`. Nếu lỗi thì dừng tại đó; không mở web với model chưa đầy đủ.
6. Chạy **ô 9** để mở web. Link HTTPS chỉ được in sau khi backend báo sẵn sàng và tunnel trả địa chỉ. Nếu mạng Kaggle chặn tunnel, xem log trong `/kaggle/working/nhat_ky/cloudflare.log`; dùng ô 10 thử trực tiếp trong notebook.
7. Upload video ngắn qua web. Xem trước video, tiêu đề, hashtag, phụ đề và thời gian từng bước. Nút **Hủy** dùng cho tải lên, hàng đợi và suy luận. **Đang hủy…** nghĩa là worker chưa thoát; **Đã hủy** mới cho phép gửi lượt tiếp theo. Tải SRT/JSON để lưu kết quả thành công. Mỗi lúc chỉ chạy một video; không dùng ô thử trực tiếp đồng thời với web.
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

## Đọc số đo hiệu năng

Notebook đo khi nạp model và trong từng lượt xử lý. Web có phần **Chi tiết hiệu năng**; nút **Tải kết quả JSON** tải cả báo cáo `hieu_nang` và các mẫu bộ nhớ.

| Số đo | Ý nghĩa |
|---|---|
| `tai_nguyen.gpu_quan_sat` | VRAM cao nhất, VRAM trống ít nhất, mức sử dụng GPU cao nhất quan sát; có tổng hợp theo giai đoạn |
| `peak_vistral_mib`, `peak_python_mib` | VRAM riêng theo PID của llama-server và Python; VRAM Python gồm cả InternVideo và CTranslate2 nếu dùng chung GPU |
| `tai_nguyen.ram_quan_sat` | RAM hệ thống cao nhất, RAM khả dụng ít nhất và RSS cao nhất của Python/Vistral |
| `tai_nguyen.pytorch_peak` | Đỉnh bộ nhớ tensor đã cấp và bộ nhớ giữ lại của allocator PyTorch; không tính CTranslate2 hoặc llama-server |
| `vistral.cac_luot` | Từng lần sửa ASR, dịch cảnh, dịch lại và sinh tiêu đề/hashtag; gồm cả yêu cầu bị lỗi |
| `so_token_prompt`, `so_token_sinh` | Token đầu vào/đầu ra do API trả về, khác giới hạn `max_tokens` |
| `giay_doc_prompt_server`, `giay_sinh_server` | Thời gian đọc prompt và sinh token do llama-server báo |
| `token_giay_sinh` | Số token sinh chia thời gian sinh của server; tốc độ gộp bằng tổng token chia tổng thời gian có số đo |
| `token_prompt_tu_cache` | Phần prompt được tái sử dụng; cần xem khi so tốc độ giữa các lượt |
| `giay_den_chu_dau` | Thời gian phía client tới đoạn chữ đầu tiên nhận qua HTTP streaming, không phải phép đo chính xác một token GPU |
| `giay_http`, `token_giay_toan_yeu_cau` | Toàn bộ yêu cầu HTTP; gồm chờ, đọc prompt, sinh và truyền dữ liệu |
| `internvideo` | Thời gian từng lượt mô tả kèm khoảng bắt đầu/kết thúc của đoạn |

Các số đo dùng giây và MiB (1 MiB = 1.048.576 byte). NVML/RAM lấy mẫu mỗi `CHU_KY_DO_GIAY = 0.25` giây và tại ranh giới giai đoạn, có thể bỏ lỡ đỉnh ngắn. Việc đo có chi phí nhỏ. RSS có thể chứa bộ nhớ chia sẻ, không cộng hai RSS thành RAM riêng tuyệt đối. Chỉ số GPU NVML là thiết bị vật lý, còn cấu hình PyTorch là chỉ số GPU logic; báo cáo giữ UUID và `CUDA_VISIBLE_DEVICES` để đối chiếu.

Trường không đọc được giữ `null`, web hiện “Chưa có số đo”; xem `canh_bao` để biết NVML có lỗi không. Timing Vistral lấy từ phản hồi của llama-server đã bật `--perf`, không suy diễn từ tốc độ mạng. Lỗi hết token vẫn ghi lượt gọi trước khi báo lỗi.

- Nạp/làm nóng: `/kaggle/working/nhat_ky/do_khoi_dong.json`.
- Mỗi video: `do_hieu_nang.json` trong thư mục kết quả, kể cả khi xử lý thất bại mà Python còn hoạt động. File `ket_qua.json` của lượt thành công chứa cùng báo cáo.
- `giay_yeu_cau_va_thu_do` gồm pipeline, ghi kết quả ban đầu và dừng bộ đo; chưa gồm ghi chính báo cáo đo. Chỉ số `thoi_gian.xu_ly` dùng để xét mục tiêu pipeline, còn bộ đếm trình duyệt là thời gian người dùng phải chờ.

Nếu runtime bị hệ thống tắt do hết RAM thì không bảo đảm ghi được báo cáo cuối.

## So hai cách phân bố GPU

Mặc định vẫn `GPU_THI_GIAC = 0`, `GPU_WHISPER = 1`, `GPU_NGON_NGU = 1`. Muốn thử InternVideo + Whisper trên GPU 0 và Vistral riêng GPU 1, đổi **`GPU_WHISPER = 0` trong ô cấu hình trước khi nạp model**. Kết thúc phiên cũ rồi chạy phiên mới, tránh hai bộ model chiếm bộ nhớ cùng lúc. Chỉ đổi biến sau khi đã nạp không di chuyển model.

Chạy cùng 3–5 video, cùng prompt, giới hạn token và thứ tự ở hai cấu hình; giữ thông số máy/GPU tương đương. Tải JSON từng lượt, đối chiếu `token_giay_sinh`, thời gian đọc prompt, `thoi_gian.xu_ly`, số token thực tế và peak VRAM/RAM. Xem cả token cache và video đầu tiên để tránh nhầm lợi ích cache/làm nóng với lợi ích đổi GPU. Không chọn cấu hình chỉ dựa vào tốc độ sinh nếu tổng thời gian tăng hoặc không đủ VRAM.

## Thuật toán hiện dùng

Âm thanh mono 16 kHz → Silero VAD (threshold 0,5; lời tối thiểu 250 ms; lặng tối thiểu 300 ms) → AdaptiveDetector (threshold 3,0; cảnh tối thiểu 0,6 giây) → hợp nhất master timeline bằng thuật toán trong `src/segmentation/merge.py`. Gộp biên gần 0,4 giây, đoạn quá ngắn 0,8 giây; tỉ lệ lời 0,5; gộp non-speech ngắn dưới 2,5 giây rồi chia đều non-speech dài quá 8 giây.

Whisper CT2 FP16 chạy trên vùng speech của master timeline, **beam 5**, `length_penalty=0.8`, `temperature=0`, `condition_on_previous_text=False`, `vad_filter=False` vì đã phân VAD ở trước. Timestamp được cộng về timeline gốc. Không gộp adapter hoặc nạp model lại cho mỗi video. Cấu hình này vẫn khác luồng Transformers/PEFT Bảng 4.2, nên phải đo lại WER, không lấy số bảng cũ làm kết quả web.

Thị giác dùng **mọi đoạn** của timeline, không còn giới hạn 4/7 đoạn. Cửa sổ hình ảnh dài hơn 8 giây được chia đều, mỗi cửa sổ lấy 8 frame 224×224 và làm mờ mặt. Ví dụ 60 giây không lời, không chuyển cảnh → 8 cửa sổ 7,5 giây → 8 lượt InternVideo. Việc chia cửa sổ hình ảnh không cắt transcript lời nói. InternVideo giữ `max_new_tokens=256`, beam 1, `do_sample=False`, phạt lặp 1,1. Bộ quyết định chọn riêng mô tả khoảng lặng của toàn bộ thiết kế KLTN vẫn chưa được triển khai trong demo.

Số lượt InternVideo tăng và Whisper beam tăng có thể làm vượt 100 giây; cần dùng log để đo lại, không bảo đảm thời gian dựa trên bản cũ.

## Tiêu đề và xử lý văn bản

- Hai mẫu tiêu đề của mỗi video lấy từ `ref_captions (2).xlsx`, chỉ dùng **40 video dev**, không lấy caption test. Bản trích có mã video và SHA-256 nguồn ở `colab/mau_tieu_de_dev.json`; notebook nhúng dữ liệu rõ chữ, không cần upload thêm file. Mỗi lượt chọn hai video cùng chủ đề, ưu tiên cùng loại có/không lời và độ gần từ vựng. Đây là ví dụ trong prompt, không huấn luyện lại model.
- Yêu cầu tiêu đề một câu/cụm hoàn chỉnh, mục tiêu 6–16 từ, tối đa 110 ký tự, bám bằng chứng và đúng tiếng Việt. Cấu trúc không đạt hoặc chứa các lỗi đã quan sát như “đùn nước”, “nửa đứng” sẽ được yêu cầu viết lại một lần; không cắt cứng chuỗi giữa chừng. Nếu vẫn sai thì báo lỗi để kiểm tra. Đây chưa phải bộ kiểm tra mọi lỗi chính tả/ngữ nghĩa tiếng Việt.
- Không lọc stopword, không bỏ từ “không”, “chưa”, tên riêng hoặc số trong transcript. Chuẩn Unicode NFC và khoảng trắng; giữ nguyên `van_ban_tho` của CT2. Các vùng không lời bị loại ở bước VAD âm thanh, vẫn có thể nhận nhầm và cần kiểm tra chất lượng.
- Hàm cũ làm sạch caption chỉ giữ dòng đầu và tối đa hai câu. Bản mới giữ các dòng/câu nội dung, bỏ định dạng Markdown, emoji và hashtag khỏi phần tiêu đề. Mô tả cảnh chuẩn hóa khoảng trắng và bỏ tiền tố kiểu “Video cho thấy”, giữ chữ/số có dấu `#` trong nội dung; không dùng bộ lọc hashtag hoặc quy tắc độ dài tiêu đề để cắt mô tả.
- Bản sửa ASR giữ số và số lần xuất hiện từ phủ định/tình thái, kiểm tra độ tương đồng và tỉ lệ dài 85–115%; không đạt thì **giữ câu gốc**, không xóa câu. JSON lưu `loi_thoai_goc`, `loi_thoai_da_sua`, `nhat_ky_hieu_chinh`, `phan_doan`, `vi_du_dev_da_dung` và tiêu đề thô.

## Hủy và cập nhật phiên chạy

Backend cấp mã trước upload để hủy được từ lúc gửi tệp. Job trong hàng đợi được bỏ mà không chờ GPU. Job đang chạy kiểm tra tín hiệu tại ranh giới bước, giữa các đoạn Whisper, trước/sau mỗi lượt mô tả InternVideo và khi nhận chunk Vistral; không giết phiên Kaggle hoặc giải phóng các model. Một đoạn CT2, lượt InternVideo hoặc bước tiền xử lý đang chạy phải trả quyền điều khiển trước khi xác nhận hủy. Không công bố/tải kết quả một phần của job đã hủy.

Khi cập nhật bản có thay đổi lớp model và backend, dùng **notebook mới trong phiên mới** để tránh instance và module Python cũ còn trong RAM. Thay source trên GitHub không tự cập nhật web đang chạy. Sau khi nạp/làm nóng một lần, các video tiếp theo vẫn dùng lại model trong cùng phiên.

## Kiểm chứng bản NF4

Cảnh báo dài `Some weights ... were not used when initializing` được lưu trong `/kaggle/working/nhat_ky/internvideo_trong_so.log` thay vì in danh sách tensor lên màn hình. Các lỗi khác và kết quả kiểm định LoRA vẫn hiển thị. Nếu không ghi được log, cảnh báo gốc vẫn hiện để không mất thông tin.

Loader kiểm tra cấu hình kiến trúc, lỗi thiếu trọng số nền, số lớp 4-bit và đủ 450 tensor LoRA. LoRA dùng dtype trong checkpoint, tránh sai fingerprint do FP32 chuyển thành FP16. Có fingerprint thì đối chiếu trước nạp. Không chỉnh dữ liệu trong Dataset chỉ đọc, không tự thay checkpoint bằng một model khác khi lỗi.

Những kiểm tra đó chưa thay thế đánh giá chất lượng. Cần chạy video thật, kiểm tra nội dung mô tả, tiêu đề, hashtag và phụ đề. Các bài kiểm tra trên máy phát triển chỉ xác minh cấu trúc, tái sử dụng model và API với model giả; không xác nhận hiệu năng GPU hoặc tính đúng toàn bộ trọng số lượng tử hóa.


## Source web private, không cần ZIP

Ô 9 dùng GitHub Contents API để đọc source để lấy Python/HTML/CSS/JS trực tiếp từ một commit của nhánh main. Token chỉ nằm trong header HTTP, không lưu vào notebook, source hoặc URL. Không cần public repository và không cần upload source qua Dataset. Khi thiếu quyền, notebook báo rõ lỗi GitHub thay vì hiện hộp upload của Colab.
