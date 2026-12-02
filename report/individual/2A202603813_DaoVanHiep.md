# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Đào Văn Hiệp
- **MSSV:** 2A202603813
- **Link repo:** `https://github.com/daohiep2903/K5-L3B-Track3-DAY18-DaoVanHiep-2A202603813-MemorySystems4Agent`
- **Commit code & log đã chạy:** `a5b8616` (xây dựng trên base commit đề bài `fab9df1`)
- **Môi trường thực tế:** Python `3.12.2` trên Windows (PowerShell), chạy hoàn toàn offline trong `.venv` với các gói từ `lab/config/requirements.txt` (`pytest==8.4.2`, `python-dotenv==1.0.1`, `tabulate==0.9.0`).
- **Lệnh cài đặt và chạy lại từ root repo:**

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r lab/config/requirements.txt
.venv\Scripts\python.exe lab/tools/check_frozen.py
.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/autograder -q
.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/student -q
.venv\Scripts\python.exe lab/src/benchmark.py
```

---

## Thiết kế CP1–CP3

### 1. Tách 3 lớp bộ nhớ
- **Short-term memory (ngắn hạn theo thread):**
  - Ở `BaselineAgent` (`lab/src/agent_baseline.py`), mỗi `thread_id` có một `SessionState` riêng lưu toàn bộ danh sách `messages` trên RAM, không nén và không chia sẻ sang thread mới.
  - Ở `AdvancedAgent` (`lab/src/agent_advanced.py`), phần ngắn hạn là `keep_messages` tin nhắn gần nhất được giữ nguyên văn trong `CompactMemoryManager`.
- **Persistent memory (`User.md` bền vững theo user):**
  - `UserProfileStore` (`lab/src/memory_store.py`) ánh xạ mỗi `user_id` sang một file riêng `state/profiles/<user>/User.md`, định dạng Markdown có cấu trúc `- **key**: value` (theo các trường gợi ý của `PROFILE_FIELDS`).
  - Hỗ trợ đầy đủ `path_for`, `read_text`, `write_text`, `edit_text` (chỉ thay thế đúng 1 lần xuất hiện đầu tiên, trả `False` nếu không thấy), `file_size`, kèm helper `facts()` và `upsert_facts()`.
- **Compact memory (nén lịch sử hội thoại dài):**
  - `CompactMemoryManager` (`lab/src/memory_store.py`) theo dõi `messages`, `summary` và `compactions` độc lập theo `thread_id`.
  - Khi tổng `estimate_tokens(summary) + sum(estimate_tokens(m["content"]))` vượt `threshold_tokens` và `len(messages) > keep_messages`, phần tin nhắn cũ hơn được gom cùng `summary` cũ vào `summarize_messages(...)`. Hàm tóm tắt ưu tiên giữ lại các dòng `[fact]` đã trích xuất để nén lặp nhiều lần vẫn bảo toàn fact sớm, đồng thời giới hạn tối đa `max_items` dòng để giữ kích thước summary bị chặn.

### 2. Token estimator dùng chung
- `estimate_tokens(text)` (`lab/src/memory_store.py`) chuẩn hóa chuỗi bằng `vi_text.normalize_text`, trả `0` nếu rỗng/chỉ có khoảng trắng, và trả `max(1, (len(cleaned) + 3) // 4)` (số nguyên dương xác định) nếu có nội dung. Cả `BaselineAgent`, `AdvancedAgent` và `CompactMemoryManager` đều dùng chung một hàm này.

### 3. Xử lý correction, lọc nhiễu và câu hỏi
- `extract_profile_updates(message)` (`lab/src/memory_store.py`) tách câu bằng `vi_text.split_sentences` và loại bỏ câu hỏi (`?` hoặc các cụm nghi vấn như `phải không`, `ở đâu`, `tên gì`, `có sống ở`...).
- Với địa điểm và nghề nghiệp, câu được tách nhỏ theo mệnh đề (`,`, `;`, `:`, `nhưng`, `chứ`, `dù`, `tuy`):
  - Các mệnh đề chứa tín hiệu phủ định/nhiễu (`không còn`, `không sống`, `đi họp`, `câu đùa`, `ví dụ cũ`, `đừng nói`, `thông tin cũ`...) bị bỏ qua.
  - Chỉ mệnh đề khẳng định hiện tại (hoặc mẫu chuyển đổi `cập nhật từ X sang Y`) mới được trích và ghi đè vào trường tương ứng trong `User.md`, nhờ đó fact mới thay thế hoàn toàn fact cũ thay vì liệt kê cả hai.

### 4. Cô lập user/thread và bảo vệ đường dẫn
- `UserProfileStore.path_for(user_id)` từ chối ID rỗng hoặc chứa ký tự thoát thư mục (`/`, `\`, `..`, `:`, `\x00`) bằng `ValueError`, hash hậu tố đối với ID có ký tự đặc biệt để tránh trùng file giữa 2 user khác nhau, và kiểm tra `target.resolve().is_relative_to(root_dir.resolve())`.
- Mỗi user có thư mục hồ sơ riêng nên không lẫn dữ liệu; `CompactMemoryManager` và các bộ đếm token tách riêng theo `thread_id`.

---

## Hai bảng benchmark CP4

Nguồn log chạy thật: `lab/results/benchmark.txt`.

### Bảng 1 — Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3274 | 14686 | 0.00 | 0.50 | 0 | 0 |
| Advanced | 3378 | 23748 | 1.00 | 5.00 | 409 | 0 |

### Bảng 2 — Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2706 | 22435 | 0.00 | 0.50 | 0 | 0 |
| Advanced | 2755 | 8101 | 1.00 | 5.00 | 217 | 7 |

### Công thức và phạm vi phép đo
- **Cross-session recall (`recall_points` trong `lab/src/benchmark.py`):** chuẩn hóa Unicode NFC và `casefold()` cho cả câu trả lời và từng chuỗi trong `expected_contains`. Đủ tất cả chuỗi = `1.0`, có ít nhất 1 chuỗi = `0.5`, không có chuỗi nào hoặc `expected_contains` rỗng = `0.0`.
- **Response quality (`heuristic_quality`, thang 0–5):**
  - `0.0` nếu câu trả lời rỗng.
  - `3.5 × recall_points(answer, expected)` cho độ phủ thông tin (`0 / 1.75 / 3.5`).
  - `+0.5` nếu câu trả lời không rỗng và có độ dài tối thiểu (`len >= 8`).
  - `+0.5` nếu `recall > 0` và không chứa cụm thoái thác (`chưa có thông tin`, `không biết`).
  - `+0.5` nếu `recall > 0` và ngắn gọn (`len <= 240`), sau đó kẹp trong `[0.0, 5.0]`.
  - *Lưu ý:* Đây là heuristic offline phục vụ so sánh định lượng lặp lại được, không thay thế đánh giá ngữ nghĩa của LLM thật.
- **Phạm vi cộng token/prompt/compact (`run_agent_benchmark`):**
  - `Agent tokens only`: tổng `estimate_tokens(user) + estimate_tokens(assistant)` của mọi lượt ở tất cả training thread và recall thread.
  - `Prompt tokens processed`: tổng ngữ cảnh thực sự đưa vào từng lượt (Baseline: toàn bộ lịch sử thread + tin hiện tại; Advanced: `User.md` + `summary` + recent messages, tin hiện tại tính đúng 1 lần) trên toàn bộ training và recall threads.
  - `Compactions`: tổng số lần compact của toàn bộ training và recall threads trong suite.
  - `Memory growth (bytes)`: tổng chênh lệch kích thước `User.md` sau trừ trước của mọi user trong suite (Baseline luôn bằng `0`).
- **State sạch và đối chiếu 2 lần chạy:** Mỗi suite chạy trong một `tempfile.TemporaryDirectory` riêng qua `dataclasses.replace(config, state_dir=...)`. Khi chạy `lab/src/benchmark.py` 2 lần độc lập liên tiếp, cả 2 bảng cho kết quả **trùng khớp 100%** ở mọi cột.

---

## Phân tích và test CP5

### 1. Phân tích hành vi và trade-off
- **Recall qua instance mới:** `AdvancedAgent` ghi trực tiếp fact đã trích vào file `User.md` trên đĩa và đọc lại qua `UserProfileStore.facts(user_id)` khi trả lời. Vì vậy khi tạo instance mới ở thread mới (không còn RAM cũ), agent vẫn đạt recall `1.00`, trong khi `BaselineAgent` chỉ nhớ trong cùng thread nên recall chéo phiên bằng `0.00`.
- **Vì sao Advanced tốn prompt token hơn ở hội thoại ngắn (Standard):** Ở Standard benchmark, mỗi hội thoại chỉ có 10–11 lượt ngắn nên chưa vượt ngưỡng `compact_threshold_tokens=600` (`Compactions = 0`). Trong khi đó, mỗi lượt Advanced đều phải nạp thêm nội dung `User.md` vào prompt context, khiến tổng `Prompt tokens processed` cao hơn Baseline (`23748` so với `14686`, tăng ~61.7%). Đây là chi phí cố định của persistent memory trên hội thoại ngắn.
- **Tác động của compact memory ở thread dài (Stress):** Ở Stress benchmark (16 lượt dài), Baseline giữ toàn bộ lịch sử khiến prompt load tăng theo cấp số cộng (`22435` tokens). Advanced kích hoạt `7` lần nén, thay lịch sử cũ bằng summary gọn và chỉ giữ `4` tin gần nhất, kéo `Prompt tokens processed` xuống còn `8101` tokens (**giảm 63.9%**) trong khi vẫn giữ recall `1.00`.
- **Memory growth, rủi ro fact sai, mất thông tin và giới hạn so khớp chuỗi:**
  - `User.md` tăng thêm `409` bytes (Standard) và `217` bytes (Stress). Nếu không kiểm soát hoặc không ghi đè theo khóa, file hồ sơ sẽ phình to theo thời gian và làm tăng chi phí prompt ở mọi lượt về sau.
  - Nếu bộ trích xuất heuristic nhận nhầm nhiễu hoặc câu đùa thành fact thật, thông tin sai sẽ tồn tại bền vững qua nhiều phiên cho tới khi có correction mới.
  - Khi nén lặp (`summarize_messages`), các chi tiết phụ/trivia không nằm trong `[fact]` có thể bị cắt bỏ khi vượt `max_items`.
  - Chấm recall theo so khớp chuỗi con (`expected_contains`) có giới hạn: một câu trả lời liệt kê cả fact cũ lẫn fact mới vẫn có thể đạt `1.0` nếu không có test phủ định (negative assertion) kiểm tra giá trị cũ không xuất hiện.

### 2. Bộ test cá nhân và lỗi đã sửa
- **4 test cốt lõi + 1 ca ngoài dataset** trong `lab/tests/student/test_agents.py`:
  1. `test_user_markdown_read_write_edit`: kiểm tra tạo, đọc, sửa đúng 1 lần, trả `False` khi không tìm thấy, cách ly giữa 2 user và chặn `../../escape` bằng `ValueError`.
  2. `test_compact_trigger`: kiểm tra kích hoạt compact khi vượt ngưỡng, giữ đúng `keep_messages` tin gần nhất, bảo toàn fact sớm trong `summary` và tách biệt thread khác.
  3. `test_cross_session_recall`: kiểm tra Baseline nhớ cùng thread / quên thread mới / không tạo `User.md`, còn Advanced tạo instance mới vẫn nhớ đúng.
  4. `test_compact_reduces_prompt_load_on_long_thread`: đối chứng trên 24 lượt dài chứng minh `0 < advanced.prompt_token_usage < baseline.prompt_token_usage` và `advanced.compaction_count > 0`.
  5. `test_out_of_dataset_correction_and_noise_isolation` *(ca ngoài dataset)*: dùng tên/địa danh/nghề mới (`Minh Quân`, `Cần Thơ → Quy Nhơn`, `data engineer → AI engineer`, nhiễu `Singapore` đi họp, câu đùa `CEO`, user thứ 2 ở `Hải Phòng`) để kiểm chứng tổng quát hóa.
- **Bằng chứng log:**
  - Autograder (`lab/results/pytest-core.txt`): `27 passed`
  - Student tests (`lab/results/pytest-student.txt`): `5 passed`
- **Lỗi thực tế đã phát hiện và khắc phục:**
  1. **Lỗi 1 (CP1/CP3):** Chuỗi `"còn ở"` nằm trong `_QUESTION_CUES` khiến câu đính chính `"giờ mình đang ở Huế chứ không còn ở Đà Nẵng"` bị phân loại nhầm thành câu hỏi và bỏ qua. **Cách sửa:** loại `"còn ở"` khỏi `_QUESTION_CUES` (chỉ giữ `"có sống ở"` và dấu `?`). **Kiểm chứng:** chạy lại trích xuất trên `conversations.json` thấy `conv-03` cập nhật ngay `location: Huế`.
  2. **Lỗi 2 (CP2):** `_NAME_PATTERNS` thiếu cờ `(?i:...)` cho đại từ nên không bắt được câu viết hoa đầu câu `"Mình tên là Lan Anh."`, làm fail `test_baseline_same_thread_and_fresh_thread`. **Cách sửa:** dùng inline `(?i:...)` cho phần tiền tố đại từ. **Kiểm chứng:** `cp1` và `cp2` pass `13/13`.
  3. **Lỗi 3 (CP5):** Test cá nhân `test_cross_session_recall` dùng câu ngoài dataset `"Mình đang sống ở Quy Nhơn và làm data engineer."` đã phát hiện `_PROFESSION_PATTERNS` chưa hỗ trợ cụm `"và làm"`. **Cách sửa:** bổ sung `và làm` vào `_PROFESSION_PATTERNS`. **Kiểm chứng:** chạy lại toàn bộ `pytest-core.txt` (`27 passed`) và `pytest-student.txt` (`5 passed`).

---

## Bonus và tự đánh giá

### 1. Phần mở rộng đã thực hiện (B1 & B2)
- **B1 — Confidence threshold có tác dụng (`+3/3`):**
  - *Triển khai:* Hàm `extract_profile_updates_with_confidence` (`lab/src/memory_store.py`) gán điểm tin cậy xác định cho từng fact: câu rào đón/chưa chắc chắn (`có lẽ`, `hình như`, `chưa chắc`, `dự định`...) nhận `0.45`; khẳng định trực tiếp nhận `0.90`; câu đính chính tường minh (`đính chính`, `không còn`, `chuyển sang`...) nhận `0.95`. `AdvancedAgent._reply_offline` chỉ ghi vào `User.md` các fact có `confidence >= config.confidence_threshold` (mặc định `0.7`).
  - *Đối chứng trước/sau (`test_bonus_b1_confidence_threshold_before_and_after`):*
    - **Trước (`confidence_threshold=0.0`):** câu phỏng đoán `"Có lẽ mình sẽ chuyển sang sống ở Hải Phòng."` ghi đè `location` từ `Huế` thành `Hải Phòng`.
    - **Sau (`confidence_threshold=0.7`):** câu phỏng đoán (`0.45 < 0.7`) bị chặn và ghi nhận trong `last_rejected_low_confidence`, `User.md` giữ nguyên `Huế`; khi người dùng đính chính rõ ràng sang `Đà Nẵng` (`0.95 >= 0.7`), hồ sơ vẫn cập nhật đúng.
  - *Lợi ích & rủi ro:* Giảm nguy cơ làm bẩn `User.md` bởi ý định mơ hồ/suy đoán; rủi ro là nếu đặt ngưỡng quá cao có thể bỏ sót sở thích mới được diễn đạt nhẹ nhàng.
- **B2 — Memory decay có kiểm soát (`+3/3`):**
  - *Triển khai:* `UserProfileStore.record_fact_activity` và `apply_memory_decay` (`lab/src/memory_store.py`) kết hợp tùy chọn `enable_decay=True`, `decay_max_age_steps`, `decay_min_hits_to_pin` trong `AdvancedAgent` (tắt mặc định ở core để không ảnh hưởng giao thức chuẩn). Metadata `last_step` và `hits` được lưu xác định theo lượt (`decay_meta.json`, không phụ thuộc đồng hồ hệ thống). Fact được giữ nếu thuộc `protected_keys` (`name`), được củng cố đủ tần suất (`hits >= min_hits_to_pin`), hoặc chưa quá tuổi (`current_step - last_step <= max_age_steps`).
  - *Đối chứng (`test_bonus_b2_controlled_memory_decay_and_tradeoff`):* Trên cùng chuỗi 9 lượt (`max_age=5`, `min_hits=3`), khi bật decay: kích thước `User.md` giảm rõ rệt so với không bật decay; `name` (được bảo vệ) và `location: Huế` (`hits=3`) vẫn được giữ và recall đúng; hai fact ít nhắc (`favorite_food: mì Quảng`, `pet: bé corgi tên Bơ`, `hits=1`, `age > 5`) bị loại bỏ.
  - *Tác động recall & rủi ro quên fact còn đúng:* Decay giúp kiểm soát `memory_growth_bytes` và giảm tải prompt khi hội thoại kéo dài nhiều phiên, nhưng đánh đổi bằng **nguy cơ false-forgetting** — các fact vẫn còn đúng (ví dụ thú cưng hay món ăn yêu thích) nhưng lâu không được nhắc lại sẽ bị xóa và làm giảm cross-session recall.
- **B3 — Live mode (`0/4`):** Không thực hiện (chạy 100% offline, không dùng API key hay secret).
- **Lệnh tái hiện và log bonus:** `.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/student/test_bonus_b1_b2.py -v` → log sạch tại `lab/results/pytest-bonus.txt` (`2 passed`).

### 2. Tự đánh giá (tách riêng Core và Bonus)

| Mã | Tiêu chí | Tự chấm | Ghi chú bằng chứng |
|---|---|---:|---|
| C1 | Estimator dùng chung, ổn định | 5/5 | `estimate_tokens` trong `memory_store.py`, pass `cp1` |
| C2 | CRUD hồ sơ và bảo vệ đường dẫn | 10/10 | `UserProfileStore`, pass test CRUD/isolation/path |
| C3 | Compact memory có tác dụng | 15/15 | `CompactMemoryManager`, `summarize_messages`, pass `cp1` & stress |
| C4 | Baseline và counter | 10/10 | `BaselineAgent`, pass `cp2` |
| C5 | Persistent recall qua instance mới | 15/15 | `AdvancedAgent`, pass `cp3` |
| C6 | Correction, nhiễu, tách user | 10/10 | `extract_profile_updates`, pass `cp3` và ca ngoài dataset |
| C7 | Định nghĩa 6 chỉ số benchmark | 10/10 | `recall_points`, `heuristic_quality`, bảng 6 cột |
| C8 | Giao thức benchmark thống nhất | 10/10 | `run_agent_benchmark`, `TemporaryDirectory`, 2 lần chạy trùng khớp |
| C9 | Test cá nhân | 5/5 | 4 test cốt lõi + 1 test ngoài dataset trong `test_agents.py` |
| C10 | Báo cáo và bằng chứng | 10/10 | Báo cáo đúng tên, 3 log thật trong `lab/results/`, `FROZEN OK` |
| | **Tổng bắt buộc** | **100/100** | |
| B1 | Confidence threshold có tác dụng | +3/3 | `extract_profile_updates_with_confidence`, `pytest-bonus.txt` |
| B2 | Memory decay có kiểm soát | +3/3 | `apply_memory_decay`, đối chứng decay ON/OFF trong `pytest-bonus.txt` |
| B3 | Live mode | +0/4 | Không thực hiện |
| | **Tổng bonus (riêng)** | **+6/10** | |

- **Phần còn hạn chế:** Bộ trích xuất offline dựa trên quy tắc/regex và danh sách địa danh cho sẵn (`vi_text.KNOWN_LOCATIONS`) nên vẫn có thể bỏ sót các cách diễn đạt quá gián tiếp hoặc địa danh ngoài danh sách khi so với LLM thật; chưa triển khai B3 (Live mode).

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI sử dụng:** Trợ lý AI coding (Antigravity / Gemini) hỗ trợ rà soát yêu cầu đề bài, gợi ý cấu trúc tách mệnh đề cho tiếng Việt, viết test và chẩn đoán lỗi khi test fail. Toàn bộ code, test, log và phân tích đều đã được tự chạy kiểm chứng trực tiếp trên máy cục bộ bằng `check_frozen.py`, `test_lab.py` (autograder + student) và chạy `benchmark.py` 2 lần độc lập.
- **Tài liệu tham khảo:** Các tài liệu chuẩn của repo đề bài (`README.md`, `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/student_guide.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`).
- **Khó khăn và quyết định thiết kế:**
  - Khó khăn lớn nhất là phân biệt mệnh đề khẳng định hiện tại với mệnh đề phủ định/nhiễu trong cùng một câu tiếng Việt (ví dụ đính chính nơi ở hoặc câu đùa nghề nghiệp). Quyết định tách câu theo mệnh đề và lọc tín hiệu phủ định trước khi trích giúp xử lý sạch các câu phức mà không phải viết luật ăn khớp cứng theo dataset.
  - Khó khăn thứ hai là giữ được fact sớm qua nhiều vòng compact mà không để summary phình to vô hạn. Quyết định tách riêng các dòng `[fact]` và ưu tiên bảo lưu chúng trước phần snippet gần nhất giúp vừa vượt qua test nén lặp nhiều lần vừa giảm gần 64% prompt token ở stress test.
