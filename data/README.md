# 🎙️ Vietnamese Podcast Dataset for LLM Fine-tuning

## Giới thiệu bản dựng
Bộ dữ liệu này được xây dựng hoàn toàn từ kho nội ngữ liệu tri thức của kênh truyền thông **Vietcetera**. Mục tiêu của dataset nhằm phục vụ quá trình huấn luyện tinh chỉnh (**Fine-tuning**), hỗ trợ so sánh hiệu năng trực tiếp giữa hai kiến trúc **Transformer** và **Mamba** trong bài toán giao tiếp, sinh văn bản thuần tiếng Việt (Causal Language Modeling) trên các chuỗi văn bản ngữ cảnh dài (Long-context).

* **Nguồn dữ liệu gốc:** Toàn bộ các video nằm trong **Tab "Podcast"** thuộc kênh YouTube chính thức của **Vietcetera** (bao gồm các chương trình hàng đầu như *Have A Sip, EduStation, Yêu Lành, Vietnam Innovators, Kháng Thương, M.A.D.,...*).

---

## Quy trình thu thập và Tiêu chí loại trừ (Data Filtering)
Trong quá trình tương tác với API hệ thống và trích xuất dữ liệu, tổng số lượng video được ghi nhận ban đầu trên Tab Podcast là **1,005 videos**. Tuy nhiên, để đảm bảo tính đồng nhất, sạch sẽ và an toàn cho bộ từ vựng (Vocabulary) của Tokenizer, dữ liệu được sàng lọc. 

Kết quả cuối cùng hệ thống đã tải và đóng gói **911 tệp transcript **. Khối lượng **94 videos** còn lại bị loại bỏ trong quá trình cào dữ liệu bởi các lý do khách quan sau:
* **Video riêng tư (Private/Deleted Videos):** Các tập podcast đã bị ẩn, xóa hoặc chuyển sang chế độ riêng tư từ phía kênh chủ quản.
* **Không có phụ đề tiếng Việt khả dụng:** Các tập podcast sử dụng hoàn toàn bằng tiếng nước ngoài (không có bản dịch đi kèm) hoặc thuật toán nhận diện giọng nói tự động của YouTube không thể kết xuất được file text tiếng Việt.
* **Yêu cầu xác minh độ tuổi (Age-restricted):** Một số series nội dung (ví dụ: *Cởi Mở Happy Hour*) bị YouTube gắn cờ giới hạn độ tuổi, yêu cầu quyền truy cập nâng cao thông qua xác thực cookie tài khoản người dùng nên hệ thống tự động bỏ qua để bảo mật luồng cào dữ liệu tự động.

---

## Thông số Dataset

Dưới đây là số liệu thực tế được trích xuất trực tiếp từ kho dữ liệu sau khi chạy nghiệm thu:

| Chỉ số cấu hình | Giá trị thống kê | Ghi chú |
| :--- | :--- | :--- |
| **Tổng số lượng tệp (Videos)** | 911 file JSON | Mỗi file tương ứng với 1 tập podcast hoàn chỉnh |
| **Tổng dung lượng lưu trữ thô** | 323.41 MB | Dung lượng cấu trúc dữ liệu trên đĩa cứng |
| **Tổng số lượng từ (Word Count)** | 24,367,843 từ | Số lượng từ thuần Việt sau khi làm sạch rác hệ thống |
| **Tổng số lượng Token (Ước tính)** | **31,678,195 Tokens** | Hệ số quy đổi tiêu chuẩn ($1 \text{ word} \approx 1.3 \text{ tokens}$) |

> **Khuyến nghị cấu hình Training:** Vì thời lượng hội thoại của một tập podcast rất dài, khi nạp dữ liệu vào GPU để Fine-tune (QLoRA), khuyến nghị cấu hình tham số `max_seq_length` cố định ở mức **2048** hoặc **4096** tokens để tối ưu hóa bộ nhớ VRAM của GPU Nvidia T4 (16GB) trên Colab/Kaggle, tránh lỗi `CUDA Out of Memory`.

---

## Cấu trúc dữ liệu thô (JSON)
Mỗi tập podcast được bảo toàn cấu trúc trong một file `.json` riêng biệt:
```json
{
    "video_id": "Mã ID định danh video",
    "title": "Tiêu đề tập podcast",
    "playlist_name": "Tên danh sách phát",
    "video_link": "[https://www.youtube.com/watch?v=](https://www.youtube.com/watch?v=)...",
    "transcript": [
        {
            "text": "Nội dung câu nói thô",
            "start": 0.12,
            "duration": 2.45
        }
    ]
}
## Cấu trúc dữ liệu huấn luyện sau xử lý (JSONL)
toàn bộ các file JSON thô sẽ được nạp vào RAM, loại bỏ hoàn toàn các mốc thời gian (start, duration), làm sạch khoảng trắng thừa và nối thành một chuỗi String đặc duy nhất.
Dữ liệu được đóng gói theo cấu trúc Chat Template tiêu chuẩn để mô hình học cách giao tiếp:
{
    "messages": [
        {
            "role": "system",
            "content": "Bạn là một trợ lý ảo am hiểu sâu sắc, có phong cách trò chuyện và chia sẻ tri thức giống như chương trình EduStation."
        },
        {
            "role": "user",
            "content": "Hãy chia sẻ cho tôi nghe về nội dung liên quan đến chủ đề: [Tiêu đề tập podcast dựa trên thẻ title]"
        },
        {
            "role": "assistant",
            "content": "[Toàn bộ chuỗi String nội dung hội thoại đặc kéo dài liên tục của cả tập podcast đã được làm sạch]"
        }
    ]
}
Ghi chú: Tệp tin .jsonl cuối cùng sẽ các dòng dữ liệu cấu trúc như trên, mỗi dòng đại diện cho một tập podcast hoàn chỉnh, giúp mô hình tối ưu hóa khả năng học ngữ cảnh chuỗi dài.
