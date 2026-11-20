# Đánh giá transcript Whisper + LoRA trên 140 video

Tham chiếu: data/annotations/ref_transcripts.csv hiện có, không sửa nội dung.
Kết quả chính WER_LoRA_dev.csv và WER_LoRA_test.csv dùng đúng chuẩn hóa của bảng 4.2 cũ: NFC, chữ thường, thay dấu câu bằng khoảng trắng, bỏ danh sách từ đệm cố định, gộp khoảng trắng. Đơn vị là âm tiết theo khoảng trắng; không phải tách từ tiếng Việt bằng bộ phân từ.
WER tổng = tổng(S+D+I)/tổng(N), không phải trung bình WER từng video.
KTC 95%: percentile bootstrap theo video, phân tầng chủ đề, 5000 lượt, seed=42.

WER_tong_hop.csv có thêm normalization=notebook_friend để kiểm tra độ nhạy: không bỏ từ đệm, thay dấu câu và dấu gạch dưới bằng khoảng trắng, giống cách chấm trong Whisper_112_Video.ipynb. Không trộn hai quy tắc trong cùng bảng so sánh.
Không có bộ lọc câu ảo giác ở lượt ASR LoRA này, do đó không ghi 0 vào cột câu ảo giác bị loại như thể đã đo.
Không kết luận LoRA tốt hơn Whisper gốc từ chênh lệch điểm cũ: cần chấm lại hai đầu ra trên đúng cùng tham chiếu, cùng chuẩn hóa; hai cách phân đoạn/suy luận hiện còn khác nhau.
Transcript near_token_limit cần đối chiếu âm thanh, không tự cắt bỏ văn bản hoặc sửa nhãn. Kết quả này chưa xác minh nhãn bằng việc nghe âm thanh.
