# Cloud Presales Agent

**Trợ lý AI cho đội presales cloud: tính chi phí, ước tính cấu hình và tra cứu tài liệu sản phẩm CMC Cloud, đồng thời tự kiểm tra từng con số trước khi đưa cho người dùng.**

---

## Dự án này giải quyết vấn đề gì?

Nhân viên presales phải trả lời khách hàng liên tục những câu giống nhau: *"Backup 500 GB mất bao lâu?"*, *"Ứng dụng 1.000 người dùng cần máy chủ cỡ nào?"*, *"Dịch vụ có cam kết SLA bao nhiêu?"*. Phần lớn câu trả lời là **con số sẽ đi thẳng vào báo giá**, nên sai một con số là mất uy tín.

Chatbot thông thường không giải quyết được việc này. Chúng **bịa số rất tự tin**, không phân biệt được câu hỏi tính toán với câu hỏi tra cứu, và không học được gì từ lỗi sai.

Dự án này xây một trợ lý khác ở 4 điểm:

| | Chatbot thông thường | Trợ lý này |
|---|---|---|
| Con số | Do AI "nghĩ ra" | Lấy từ **công cụ tính toán** hoặc **tài liệu thật**; AI không được tự đặt số |
| Kiểm tra | Không có | Mọi câu trả lời được **một AI khác đối chiếu với dữ liệu gốc** trước khi gửi đi |
| Khi không chắc | Vẫn trả lời như đúng | Nói rõ phần nào chưa xác minh được, kèm ⚠️ cảnh báo |
| Học từ lỗi | Không | Ghi nhớ các chỉnh sửa **đã được người duyệt** và áp dụng cho lần sau |

---

## Hệ thống hoạt động như thế nào?

```mermaid
flowchart TD
    U([Người dùng đặt câu hỏi]) --> C{Đã có câu trả lời<br/>sẵn cho câu này?}
    C -- "Có (câu hỏi trùng / câu mẫu đã duyệt)" --> A([Trả lời ngay,<br/>không tốn lượt gọi AI])
    C -- Chưa --> S[Điều phối viên<br/>hiểu câu hỏi thuộc loại nào]
    S -- Tính toán --> K[Chuyên gia tính toán<br/>dùng công cụ tính chính xác]
    S -- Tra cứu tài liệu --> D[Chuyên gia tài liệu<br/>tìm trong kho tài liệu sản phẩm]
    S -- Trò chuyện chung --> G[Trả lời trực tiếp]
    K --> V{Kiểm tra số liệu:<br/>câu trả lời có khớp<br/>dữ liệu gốc không?}
    D --> V
    V -- Khớp --> OK([Gửi câu trả lời ✅])
    V -- "Không khớp (lần 1)" --> R[Tự soạn lại] --> V
    V -- "Vẫn không khớp" --> W([Gửi kèm cảnh báo ⚠️])
    G --> OK
```

Nói đơn giản:

1. **Kiểm tra xem đã có câu trả lời sẵn chưa.** Câu hỏi giống hệt câu đã hỏi trước đó, hoặc trùng với một câu hỏi thường gặp đã được người duyệt soạn sẵn, sẽ được trả lời ngay mà không tốn chi phí AI.
2. **Hiểu yêu cầu.** Một "điều phối viên" xác định câu hỏi cần **tính toán**, cần **tra tài liệu**, hay chỉ là **trò chuyện**, rồi chuyển cho đúng chuyên gia.
3. **Làm việc bằng dữ liệu thật.** Chuyên gia tính toán dùng công thức lập trình sẵn, nên không bao giờ "đoán" số. Chuyên gia tài liệu tìm đúng đoạn tài liệu liên quan và trích nguồn.
4. **Tự kiểm tra.** Một AI độc lập đối chiếu từng con số, tên dịch vụ và điều khoản trong câu trả lời với dữ liệu gốc. Nếu không khớp, hệ thống tự sửa một lần; vẫn không khớp thì gửi kèm cảnh báo, **không bao giờ âm thầm đưa số sai**.
5. **Hiển thị minh bạch.** Câu trả lời hiện ra từng chữ ngay khi được viết. Bên cạnh có khung **"Nhật ký hệ thống"** giải thích bằng lời dễ hiểu hệ thống đang làm gì: đã hiểu yêu cầu ra sao, dùng công cụ nào, kiểm tra số liệu ra sao, mất bao lâu.
6. **Học từ góp ý.** Người dùng bấm 👎 và ghi thông tin đúng; sau khi người duyệt xác nhận, hệ thống áp dụng chỉnh sửa đó cho các câu hỏi tương tự về sau.

---

## Hình ảnh hệ thống

**Màn hình chính:** danh sách cuộc trò chuyện bên trái, khung chat ở giữa, "Nhật ký hệ thống" bên phải.

![Màn hình chính](docs/screenshots/home.png)

**Câu hỏi tính toán:** con số lấy từ công cụ tính, kèm thông số đầu vào. Câu hỏi đã hỏi trước đó được trả lời lại từ bộ nhớ đệm trong chưa tới 1 giây.

![Trả lời câu hỏi tính toán](docs/screenshots/calculator-answer.png)

**Câu hỏi tra cứu tài liệu:** trích nguồn tài liệu, nhãn *Verified* sau khi đối chiếu số liệu; nhật ký ghi lại từng bước.

![Trả lời câu hỏi tra cứu tài liệu](docs/screenshots/document-answer.png)

**Form liên hệ / đặt lịch tư vấn:**

![Form liên hệ](docs/screenshots/lead-form.png)

---

## Những gì dự án đã làm được

Mọi con số dưới đây đều được **đo trên hệ thống thật**, không phải ước đoán.

**🎯 Tìm đúng tài liệu**
- Tỷ lệ tìm đúng đoạn tài liệu ngay ở kết quả đầu tiên tăng từ **26,7% lên 83,3%**. Tìm đúng trong 4 kết quả đầu tăng từ **28,3% lên 96,7%** (đo ngày 21/11 trên 60 câu hỏi).
- Hiểu chữ viết tắt (KMS → Key Management Service) và có thêm kênh tìm theo từ khóa cho mã sản phẩm và con số chính xác. Trên bộ câu khó (viết tắt, tên sản phẩm, gõ không dấu), hệ thống tìm đúng **100%** trong 4 kết quả đầu.
- Có bước chấm lại độ liên quan, nhờ đó câu hỏi không có trong tài liệu sẽ được trả lời trung thực là "chưa có dữ liệu", thay vì kéo về một đoạn không liên quan.

**✅ Độ tin cậy của câu trả lời**
- Công cụ tính toán được sửa các lỗi **tính sai nhưng không báo** (sai đơn vị, nhận nhầm gói lưu trữ, không chặn giá trị vô lý).
- Mọi câu trả lời cần dữ liệu đều được kiểm tra chéo; câu chưa kiểm chứng được thì gắn cảnh báo bằng tiếng Việt.
- Câu hỏi hỏi lại người dùng ("Bạn cho mình biết dung lượng dữ liệu nhé?") không bị gắn cảnh báo sai.

**⚡ Nhanh hơn, rẻ hơn**
- Câu hỏi trùng: **0 lượt gọi AI, khoảng 0,005 giây**, so với 5 lượt gọi và 7,6 giây ở lần hỏi đầu.
- Bộ **câu trả lời mẫu đã được duyệt** cho các câu hỏi thường gặp: trả lời ngay, không tốn chi phí AI, và người dùng không phân biệt được với câu trả lời thường.
- Câu trả lời bắt đầu hiện chỉ sau khoảng **4 giây**, thay vì phải đợi toàn bộ quá trình xử lý xong.
- Dùng các mô hình AI **miễn phí**. Chúng được chọn qua benchmark: điều phối viên phân loại đúng 100% câu hỏi thử nghiệm. Khi một mô hình hết hạn mức, hệ thống tự chuyển sang mô hình dự phòng.

**🔒 An toàn**
- Mọi truy cập đều cần khóa API, có giới hạn số lần gọi để chống lạm dụng.
- Dữ liệu trên cơ sở dữ liệu được khóa, chỉ backend truy cập được.
- Góp ý của người dùng phải được **người duyệt xác nhận** mới được dùng, để không ai "dạy sai" được hệ thống.
- Có kiểm thử chống tấn công chèn lệnh (prompt injection) qua nội dung góp ý.

**🧠 Ghi nhớ hội thoại**
- Hiểu câu hỏi nối tiếp ("còn tier Archive thì sao?").
- Tải lại trang vẫn giữ nguyên cuộc trò chuyện.

**🧪 Chất lượng phần mềm**
- **316 kiểm thử tự động**, chạy trong khoảng 8 giây, không cần mạng.
- Có bộ đánh giá end-to-end, bộ đánh giá riêng cho AI kiểm tra số liệu.

---

## Công nghệ sử dụng

| Thành phần | Công nghệ | Vai trò |
|---|---|---|
| Điều phối các tác tử AI | LangGraph | Chuyển câu hỏi qua điều phối viên → chuyên gia → kiểm tra |
| Mô hình ngôn ngữ | Groq (GPT-OSS 120B / 20B, Qwen3.8), Gemini (dự phòng) | Hiểu câu hỏi, viết câu trả lời, kiểm tra |
| Hiểu nghĩa văn bản | Qwen3-Embedding-0.6B (qua API) | Tìm tài liệu theo nghĩa |
| Chấm độ liên quan | mMiniLMv2 cross-encoder (chạy trên máy) | Chọn đúng đoạn tài liệu |
| Cơ sở dữ liệu | Supabase (PostgreSQL + pgvector) | Tài liệu, hội thoại, góp ý, câu trả lời mẫu |
| Bộ nhớ đệm | Redis | Câu hỏi trùng không tốn chi phí |
| Backend / Giao diện | FastAPI / Next.js (TypeScript), Tailwind CSS, shadcn/ui, Vercel AI SDK | API có streaming; giao diện chat tiếng Việt |

---

## Dành cho kỹ thuật viên

### Cài đặt và chạy

Cần: Python 3.12+, Node.js 22.18+, [uv](https://docs.astral.sh/uv/), [Groq API key](https://console.groq.com/keys), một [Cloudflare API token](https://dash.cloudflare.com/profile/api-tokens) có quyền Workers AI (embedding Qwen3-Embedding-0.6B, free theo ngày), một [Supabase project](https://app.supabase.com) và Docker (Redis, tùy chọn).

**1. Cài đặt**

```bash
uv venv --python python3.12 .venv && source .venv/bin/activate
uv pip sync requirements.lock
npm --prefix ui ci
cp .env.example .env    # điền GROQ_API_KEY, SUPABASE_URL, SUPABASE_SECRET_KEY, API_KEYS, ADMIN_API_KEY
```

**2. Cơ sở dữ liệu và tài liệu:** trong Supabase SQL Editor, chạy `sql/schema.sql`, `sql/seed_data.sql`, rồi các file `sql/migrations/` theo thứ tự số. Sau đó nạp tài liệu:

```bash
python -m scripts.ingest_files ./docs --category Feature
```

**3. Chạy hệ thống** (backend :8000 + giao diện :8501)

```bash
docker run -d --name presales-redis -p 127.0.0.1:6379:6379 redis:7-alpine   # tùy chọn: cache
bash scripts/dev.sh
```

Mở **http://localhost:8501** (giao diện) và **http://localhost:8000/docs** (API).

**4. Kiểm thử toàn hệ thống**

```bash
python -m pytest -q && npm --prefix ui test    # toàn bộ unit test backend + giao diện, không cần mạng
python -m evals.audit --refresh                # kiểm toán toàn hệ thống: 6 tầng, điểm 0–100
```

Chi tiết: [`evals/README.md`](evals/README.md) (bộ đánh giá) và [`docs/retrieval-quality.md`](docs/retrieval-quality.md) (chất lượng truy xuất).

### Đọc log truy xuất

Mỗi lượt truy xuất tự ghi thêm vào `logs/retrieval.log`: từng khối riêng với câu hỏi,
truy vấn mở rộng (nếu có), thời gian theo UTC+07:00, phương thức tìm kiếm, trạng thái
chấm điểm, số đoạn được chọn và danh sách nguồn kèm điểm, ID. Lượt không có kết quả
được ghi rõ; điểm là độ liên quan, không phải xác suất câu trả lời đúng.
`logs/retrieval.jsonl` giữ dữ liệu có cấu trúc để phân tích tự động.

```bash
tail -f logs/retrieval.log
.venv/bin/python -m scripts.format_retrieval_logs  # tạo lại bản dễ đọc từ các lượt đã lưu
```

`RETRIEVAL_LOG_PATH` đổi vị trí JSONL; bản dễ đọc nằm cùng thư mục với đuôi `.log`
(hoặc `.readable.log` nếu đường dẫn JSONL đã có đuôi `.log`). Đặt biến này thành chuỗi
rỗng để tắt cả hai log. Log không lưu nội dung các đoạn tài liệu.

### Hạn chế hiện tại

- **Kho tài liệu chưa có tài liệu SLA, bảo mật và tuân thủ chính thức.** Câu hỏi về các chủ đề này sẽ được trả lời là "chưa có dữ liệu".
- **`RERANK_MIN_SCORE` chưa được hiệu chỉnh** trên bộ câu hỏi đã gán nhãn. Điểm reranker là độ liên quan, không phải xác suất câu trả lời đúng.
- **Cache và câu trả lời mẫu không tự cập nhật khi tài liệu thay đổi.** Nên đặt hạn dùng, hoặc xóa thủ công khi nạp lại tài liệu.
- **Chưa hỗ trợ so sánh với đối thủ:** tính năng này đã được gỡ bỏ, nên những câu hỏi đó được trả lời là không hỗ trợ.
