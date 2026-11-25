# Chạy thử trên Kaggle T4 x2

Dùng `Xu_ly_video_tren_Kaggle.ipynb`, không dùng các cell vá của phiên Colab cũ.

## Chuẩn bị Input

Tạo Dataset **private**, thêm các tài nguyên bạn có:

- Không cần ZIP source web. Notebook lấy source trực tiếp từ GitHub private bằng `GITHUB_TOKEN` trong Kaggle Secrets.
- Whisper: ưu tiên thư mục `whisper_ct2_fp16` có `model.bin`, `config.json`, tokenizer và file tiền xử lý. Nếu chưa có thì dùng `whisper_cv27_adapter.zip`; notebook gộp adapter và chuyển CT2 một lần trong phiên.
- InternVideo: có thể thêm thư mục NF4 4,76 GB đã lưu ở Drive. Giữ nguyên `config.json` đã sửa `model_config`, mọi shard safetensors, code Python, tokenizer và `lora_fingerprint.json`. Nếu không thêm model, notebook tải checkpoint gốc và lượng tử hóa khi nạp.
- Vistral: tùy chọn file `ggml-vistral-7B-chat-q4_0.gguf`; nếu thiếu thì tải Hugging Face.

Dataset nên chứa thư mục model đã giải nén, không chỉ một ZIP model. Dataset không tự đồng bộ Google Drive. Nếu có nhiều bản cùng loại, điền `DUONG_DAN_WHISPER`, `DUONG_DAN_INTERNVIDEO`, `DUONG_DAN_VISTRAL`  ở ô 1, ví dụ `Path('/kaggle/input/ten-dataset/whisper_ct2_fp16')`.

Adapter Whisper tự động nhận mọi thư mục đã giải nén (có `adapter_config.json`) hoặc tệp `.zip` trong `/kaggle/input`, kể cả khi đường dẫn dataset không chứa chữ `whisper`. Mặc định để `DUONG_DAN_ADAPTER_ZIP = None` ở ô 1 để hệ thống tự tìm; chỉ điền `Path(...)` nếu gắn nhiều nguồn cùng lúc. Code chép adapter sang ổ tạm trước khi sửa cấu hình, không ghi vào Input. Không gán thư mục LoRA này vào `DUONG_DAN_WHISPER`, vì biến đó dành cho Whisper CT2 đã chuyển đổi.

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

## Thuật toán và prompt hiện dùng

Luồng suy luận hiện dùng `correction=visual`: VAD + chuyển cảnh → master timeline Si → **chạy song song** Whisper (GPU 1, `beam=5`) và InternVideo2 (GPU 0, batch 8) khi khác GPU và có thoại → Vistral hiệu chỉnh lời nói với hình ảnh đồng bộ (`sua_asr`, batch 14 câu/lượt) → với **video có lời**, `.srt` chỉ xuất phụ đề lời thoại sạch (không chèn mô tả cảnh để tránh đoán sai chi tiết làm lệch phụ đề); với **video không lời hoàn toàn**, Vistral dịch gọn toàn bộ mô tả cảnh qua 1 lượt batch (`dich_canh_srt`) để đưa vào `.srt` → cuối cùng tổng hợp toàn bộ lời thoại + mô tả hình ảnh InternVideo2 để sinh caption toàn video, hashtag và kiểm định.

Không có lượt dịch cảnh riêng cho video có lời. InternVideo2 vẫn chạy đủ mọi đoạn để làm bằng chứng cho bước sửa ASR và sinh caption/hashtag tiếng Việt.

InternVideo sinh **1–3 câu**, tối đa **256 token**. Giữ biên Si, không gom cửa sổ qua chuyển cảnh. Non-speech dài quá 8 giây được chia ngay trong thuật toán timeline. Whisper CT2 FP16 beam 5 giữ timestamp gốc, không chạy VAD lần hai. Không coi cấu hình này là phép đo WER của bảng thí nghiệm cũ.

Prompt nằm ở **mục 4**, ô code thứ 9 khi đếm cả Markdown (`cells[8]`). Caption theo KLTN gồm **1–3 câu ngắn**, đề xuất **5–8 hashtag**; sau lọc có thể ít hơn vì không bịa thẻ cho đủ. Không dùng danh sách vài cụm sai để giả lập kiểm chính tả. Vistral nhận toàn bộ bằng chứng để duyệt; bản sửa phải được duyệt lại, lỗi kiểm định không được coi là đạt.

Đọc [báo cáo prompt và luồng](BAO_CAO_PROMPT_VA_LUONG_KAGGLE.md) để biết từng biến, cách chọn hai mẫu dev, trường JSON và những khác biệt về backend/chiến lược ví dụ so với lượt thực nghiệm KLTN. Giới hạn 100 giây được đo, không được bảo đảm khi chưa chạy video thật trên GPU.

## Hủy và cập nhật phiên chạy

Backend cấp mã trước upload để hủy được từ lúc gửi tệp. Job trong hàng đợi được bỏ mà không chờ GPU. Job đang chạy kiểm tra tín hiệu tại ranh giới bước, giữa các đoạn Whisper, trước/sau mỗi lượt mô tả InternVideo và khi nhận chunk Vistral; không giết phiên Kaggle hoặc giải phóng các model. Một đoạn CT2, lượt InternVideo hoặc bước tiền xử lý đang chạy phải trả quyền điều khiển trước khi xác nhận hủy. Không công bố/tải kết quả một phần của job đã hủy.

Khi cập nhật bản có thay đổi lớp model và backend, dùng **notebook mới trong phiên mới** để tránh instance và module Python cũ còn trong RAM. Thay source trên GitHub không tự cập nhật web đang chạy. Sau khi nạp/làm nóng một lần, các video tiếp theo vẫn dùng lại model trong cùng phiên.

## Kiểm chứng bản NF4

Cảnh báo dài `Some weights ... were not used when initializing` được lưu trong `/kaggle/working/nhat_ky/internvideo_trong_so.log` thay vì in danh sách tensor lên màn hình. Các lỗi khác và kết quả kiểm định LoRA vẫn hiển thị. Nếu không ghi được log, cảnh báo gốc vẫn hiện để không mất thông tin.

Loader kiểm tra cấu hình kiến trúc, lỗi thiếu trọng số nền, số lớp 4-bit và đủ 450 tensor LoRA. LoRA dùng dtype trong checkpoint, tránh sai fingerprint do FP32 chuyển thành FP16. Có fingerprint thì đối chiếu trước nạp. Không chỉnh dữ liệu trong Dataset chỉ đọc, không tự thay checkpoint bằng một model khác khi lỗi.

Những kiểm tra đó chưa thay thế đánh giá chất lượng. Cần chạy video thật, kiểm tra nội dung mô tả, tiêu đề, hashtag và phụ đề. Các bài kiểm tra trên máy phát triển chỉ xác minh cấu trúc, tái sử dụng model và API với model giả; không xác nhận hiệu năng GPU hoặc tính đúng toàn bộ trọng số lượng tử hóa.


## Source web private, không cần ZIP

Ô 9 dùng GitHub Contents API để đọc source để lấy Python/HTML/CSS/JS trực tiếp từ một commit của nhánh main. Token chỉ nằm trong header HTTP, không lưu vào notebook, source hoặc URL. Không cần public repository và không cần upload source qua Dataset. Khi thiếu quyền, notebook báo rõ lỗi GitHub thay vì hiện hộp upload của Colab.

## Tối ưu đọc frame InternVideo và đo nguyên nhân chậm

Bộ đọc `DocKhungHinhVideo` mở một lần cho mỗi video. Các đoạn dùng chung bộ đọc và cache tối đa 64 frame dưới dạng tensor CPU đã làm mờ, resize và chuẩn hóa; phần RAM rất nhỏ và giúp gom tới batch 8 mà không giải mã lại frame biên. Frame trùng tại biên hai đoạn được dùng lại. Cache và bộ đọc được đóng trong `with`, kể cả khi hủy hoặc lỗi, không mang dữ liệu sang video tiếp theo.

Các mốc lấy mẫu không đổi: vẫn 8 frame mỗi đoạn, beam 1, tối đa 256 token, prompt 1–3 câu; không bỏ đoạn hoặc giảm độ phân giải để đổi lấy tốc độ. Đây là tối ưu tiền xử lý, chưa có số đo xác nhận tăng tốc suy luận trên T4.

Trong JSON tải về, xem `hieu_nang.internvideo` (hoặc `internvideo` trong `do_hieu_nang.json`). Mỗi lượt có:

- `giay_doc_khung_hinh`: đọc/giải mã, làm mờ mặt và chuẩn hóa ảnh.
- `giay_chuyen_tensor`: chuyển tensor sang GPU và dtype cần dùng.
- `giay_suy_luan`: tổng thời gian mã hóa hình ảnh và sinh chữ; chưa tách riêng hai phần này.
- `so_frame_doc`, `so_frame_dung_lai`: số frame thực sự đọc và số vị trí lấy mẫu dùng cache.
- `so_token_van_ban_tra_ve`: số token khi tokenize lại mô tả đã trả về, không phải số token sinh nội bộ chính xác.
- `kv_cache_cau_hinh`: giá trị `use_cache` của generation_config ở LM. Đây chỉ là thông tin cấu hình, không chứng minh custom chat dùng cache thực tế; bản này không ép bật cache khi chưa kiểm chứng code model và GPU.

Mặc định `INTERNVIDEO_BATCH_SIZE = 8` gom tối đa 8 đoạn độc lập mỗi lượt suy luận bằng `generate_caption` (giữ nguyên prompt, 8 frame/đoạn, `do_sample=False`, `num_beams=1`, không nối các video thành một và không padding chéo độ dài vì mọi đoạn dùng chung một prompt). Nếu GPU 0 hết VRAM ở mức `8`, `_thu_batch_va_giam_khi_oom` tự dọn cache CUDA và tách đôi `8 → 4 → 2 → 1` theo đúng thứ tự thời gian. Ngoài ra `SO_CAU_SUA_ASR_MOI_LUOT = 14` gom tối đa 14 câu thoại vào một lượt `sua_asr` của Vistral để giảm số lần đọc lại prompt.

Nếu `giay_suy_luan` chiếm gần hết tổng thời gian thì sửa đọc frame chỉ giúp một phần. Muốn kết luận nhanh hơn bao nhiêu cần chạy lại cùng video, cùng model/prompt/tham số trên GPU thật, so cả mô tả và thời gian; không lấy thời gian test CPU hoặc model giả làm tốc độ T4.
