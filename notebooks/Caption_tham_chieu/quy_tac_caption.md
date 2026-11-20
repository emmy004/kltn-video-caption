# Quy tắc viết caption tham chiếu

Mỗi người phụ trách 100 video, mỗi chủ đề 25 video. Mỗi video có hai caption tham chiếu
do người phụ trách viết hoặc chỉnh từ bản nháp AI. Cách chia này có một người duyệt mỗi video.

1. Mỗi caption gồm 1–2 câu tiếng Việt, thường khoảng 20–50 từ. Video ngắn có thể ít hơn.
2. Nêu nội dung chính của toàn video, gồm đối tượng, hành động hoặc thông điệp chính.
3. Chỉ dùng thông tin có căn cứ trong hình ảnh hoặc lời thoại. Kiểm tra video đầy đủ trước khi duyệt.
4. Giữ tên riêng và số liệu khi xác nhận được. Chỗ chưa rõ dùng cách mô tả chung và ghi notes.
5. Văn phong tự nhiên, trung tính, có dấu. Tránh thêm lời quảng cáo, cảm nhận hoặc lời kêu gọi.
6. Không emoji hoặc hashtag trong caption. Giữ mỗi caption trong một ô CSV.
7. Với video không lời, tóm tắt diễn biến hình ảnh. Transcript của nhạc nền cần được phân biệt.
8. caption_1 và caption_2 có cùng nội dung đúng, khác cách diễn đạt.
9. Dùng video gốc, khung hình và transcript làm căn cứ. Caption của hệ thống đang được chấm
   và tiêu đề tác giả được tách khỏi gói tham khảo để giảm ảnh hưởng đến đáp án.
10. reviewed=1 nghĩa là người phụ trách đã xem video và xác nhận nội dung.
    Điền reviewer và caption_source, ví dụ AI_assisted_human_review hoặc human_written.

Khung hình được trích mẫu theo thời gian. Transcript và SRT trong gói có thể còn lỗi nhận dạng.
Các gói này chuẩn bị dữ liệu cho công cụ AI do mỗi người chọn; caption nháp được điền vào CSV.
Khi đưa gói vào AI, có thể yêu cầu tạo nháp cho cả 20 video, rồi kiểm tra từng video.
