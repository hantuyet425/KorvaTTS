# Tạo audio bằng GitHub Actions

Vào **Actions → Generate Audio MP3 → Run workflow**, điền nội dung vào `text`.
Giọng mặc định là Ngọc Huyền (`ngoc_huyen`), tốc độ `1.25`.

Khi chạy xong, tải artifact `korvatts-ngoc-huyen-<run_id>` để lấy `audio.mp3`,
`audio.wav`, nội dung gốc và báo cáo. Tệp được giữ 7 ngày.

Mỗi dòng văn bản được đọc thành một đoạn; khoảng nghỉ giữa đoạn là 0,38 giây.
Dấu câu trong đoạn được đưa vào model để tạo ngữ điệu. Chất lượng thực tế cần nghe thử.
Đây là KorvaTTS, không phải model Piper NHnew. Không cần huấn luyện hay Colab/Kaggle.

Model chính thức được cố định ở revision
`dogenthq/KorvaTTS@e5c8c218e93c1d8daa53bfe0e62b8fbc5a5e991d`.
Chạy 32 bước trên CPU, tải và kiểm tra model trước khi tạo audio; cache chỉ lưu model.

Có thể gửi nội dung từ công cụ ngoài bằng `workflow_dispatch` với JSON:

```json
{"ref":"main","inputs":{"text":"Nội dung cần đọc.","voice":"ngoc_huyen","speed":"1.25"}}
```

Nội dung truyền qua GitHub Actions. Với repo công khai, không gửi thông tin bí mật.
