# FocusGuard V2 — Hệ thống Giám sát Tập trung Học tập & Adaptive Pomodoro Thời gian thực

**FocusGuard V2** là hệ thống thị giác máy tính kết hợp học máy chuỗi thời gian chạy hoàn toàn trên **CPU** *(không cần GPU, không phụ thuộc PyTorch khi triển khai)*, giúp phát hiện sớm trạng thái thiếu tập trung, mệt mỏi và buồn ngủ qua webcam thông thường, đồng thời tự động đề xuất lịch **Adaptive Pomodoro** và phát cảnh báo âm thanh đa tầng.

> **Học phần:** Đồ án Học phần Học Máy (*Machine Learning*) — Khoa Công nghệ Thông tin, Đại học Sài Gòn  
> **Giảng viên hướng dẫn:** ThS. Nguyễn Thanh Phước  
> **Nhóm thực hiện:**
> - **Huỳnh Tuấn Kiệt** (`3123411170`, *Trưởng nhóm*) — Kiến trúc lõi Schema v2 & **Project 3** (Nghiên cứu, EDA, Huấn luyện & Kiểm định mô hình)
> - **Vũ Hoàng Huy** (`3124410125`) — **Project 1** (Backend REST API FastAPI, 15 endpoints, Video HUD WebM & Live MJPEG)
> - **Nguyễn Viết Khải** (`3124410139`) — **Project 2** (Frontend Web Streamlit 3 Tab, Desktop Client OpenCV 30 FPS & Kiểm thử)

---

## Mục lục
1. [Hướng dẫn Cài đặt & Khởi chạy Nhanh (Quick Start)](#1-hướng-dẫn-cài-đặt--khởi-chạy-nhanh-quick-start)
2. [Tổng quan Kiến trúc 3 Projects](#2-tổng-quan-kiến-trúc-3-projects)
3. [Bộ dữ liệu UTA-RLDD & 6 Lớp Chống Rò rỉ Dữ liệu](#3-bộ-dữ-liệu-uta-rldd--6-lớp-chống-rò-rỉ-dữ-liệu)
4. [Pipeline Xử lý Đầu-Cuối & Đặc trưng Chuỗi Thời gian](#4-pipeline-xử-lý-đầu-cuối--đặc-trưng-chuỗi-thời-gian)
5. [Kết quả Huấn luyện (`Nested 5×4 CV`) & Hiệu năng CPU](#5-kết-quả-huấn-luyện-nested-54-cv--hiệu-năng-cpu)
6. [Đặc tả 15 REST API Endpoints & Luồng Frontend ↔ Backend](#6-đặc-tả-15-rest-api-endpoints--luồng-frontend--backend)
7. [Cấu trúc Thư mục & Bộ Kiểm thử Tự động (3 Tầng)](#7-cấu-trúc-thư-mục--bộ-kiểm-thử-tự-động-3-tầng)

---

## 1. Hướng dẫn Cài đặt & Khởi chạy Nhanh (Quick Start)

> **Tất cả tài nguyên suy luận đã đóng gói sẵn trong kho mã nguồn** (`models/face_landmarker.task`, `models/models_v2b/`, `models/models_v2c/`, `data/dataset_features_cleaned.csv`). Sau khi giải nén file `.zip`, chỉ cần cài thư viện Python là chạy được **ngay lập tức (100% CPU, không cần tải thêm trọng số)**.

### Yêu cầu môi trường
- **Hệ điều hành:** Windows 10/11 *(khuyên dùng — hỗ trợ đầy đủ âm thanh `winsound`)*, hoặc macOS/Linux *(tự động fallback an toàn phần âm thanh)*.
- **Python:** `3.10` – `3.13` (64-bit; khuyến nghị `3.11`–`3.13`, môi trường kiểm thử chuẩn: Python `3.13`).
- **Phần cứng:** CPU thông thường (không cần GPU). Webcam chỉ cần cho Tab 1 / Desktop Live; nếu máy không có webcam vẫn kiểm thử đầy đủ Tab 2, Tab 3, Swagger UI và toàn bộ 3 tầng test tự động.

### Bước 1 — Tạo môi trường ảo và cài đặt thư viện
Mở terminal (PowerShell trên Windows) tại thư mục gốc dự án sau khi giải nén:

```powershell
# 1. Tạo và kích hoạt môi trường ảo (khuyến nghị để không xung đột thư viện hệ thống)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài đặt đầy đủ thư viện cho Backend, Frontend, Desktop App & Notebooks
pip install --upgrade pip
pip install -r requirements.txt
```

<details>
<summary>Lệnh kích hoạt môi trường ảo trên macOS / Linux</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
</details>

### Bước 2 — Khởi chạy Hệ thống (Backend FastAPI + Frontend Streamlit)

**Cách A — Chạy đồng thời cả 2 tiến trình bằng 1 lệnh (Windows PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1
```
*(Script tự khởi động FastAPI `:8000`, đợi nạp xong `models_v2b` và `models_v2c`, sau đó tự khởi động Streamlit `:8501`.)*

**Cách B — Mở 2 cửa sổ terminal riêng biệt (mọi hệ điều hành):**
```powershell
# Terminal 1 — Project 1: Backend REST API (cổng 8000)
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Project 2: Frontend Web UI Streamlit (cổng 8501)
python -m streamlit run src/frontend/streamlit_app.py --server.headless true --server.port 8501
```

Sau khi khởi chạy thành công, mở trình duyệt tại:
- **Giao diện Web FocusGuard (Project 2):** `http://localhost:8501`
- **Tài liệu & Kiểm thử API Swagger UI (Project 1):** `http://127.0.0.1:8000/docs`

### Bước 3 — Kịch bản Kiểm chứng Nhanh trên Trình duyệt (~3 phút)
1. **Kiểm tra trạng thái Backend (`http://127.0.0.1:8000/docs`):** Thử `GET /health` (xác nhận nạp đủ `["v2b", "v2c"]` và `face_landmarker_ready: true`) và `POST /predict/sample` (thử nhập `perclos: 1.5` để kiểm tra mã lỗi chuẩn `HTTP 422`).
2. **Tab 3 — Kiểm thử API (`Sample Playground`):** Nhấn nút nạp **Mẫu buồn ngủ (`Drowsy`)**, giữ tích *Đính kèm 11 cửa sổ lịch sử*, bấm **Gửi yêu cầu dự đoán** → xem xác suất 3 lớp, điểm `Risk S` và thẻ đề xuất **Nghỉ ngay theo đề xuất AI (10 phút)** tự cập nhật ở Sidebar.
3. **Tab 1 — Giám sát trực tiếp (`Live Webcam 30 FPS`):** Nhấn **Bật camera**, bật **Hiện điểm mốc (Landmarks)** và **Lớp phủ HUD**, nhấn **Hiệu chuẩn 3s** → thử nhắm mắt `> 1.5s` (còi ADAS Đỏ) hoặc quay mặt `> 2.0s` (nhắc tập trung R4 Vàng) và đổi nóng mô hình `v2b ↔ v2c`.
4. **Tab 2 — Phân tích video buổi học:** Tải lên 1 video ngắn (`.mp4`, `.webm`, `.mov`, tối đa `100 MB`), tích **Hiệu chuẩn 3s đầu** và **Xuất video phủ HUD**, bấm **Phân tích video** → xem biểu đồ đường `Risk Score`, tỷ lệ `%` 3 trạng thái, bảng sự kiện Rule và phát trực tiếp/tải video HUD `.webm`.

### Bước 4 (Tùy chọn) — Chạy Desktop Client OpenCV 30 FPS
> **Lưu ý:** Nếu đang bật webcam ở Tab 1 trên Web, hãy nhấn **Tắt camera** trước để giải phóng Camera 0 rồi mới mở Desktop App.

```powershell
# Chế độ kết nối tới Backend FastAPI + bật sẵn Pomodoro trên HUD
python -m src.app.webcam_app --api-url http://127.0.0.1:8000 --pomodoro --pomodoro-work 25 --pomodoro-break 5

# Chế độ chạy độc lập ngoại tuyến (không cần bật API server)
python -m src.app.webcam_app
```

| Phím | Chức năng trên cửa sổ Desktop HUD 30 FPS |
| :---: | :--- |
| **`C`** | **Hiệu chuẩn cá nhân (`3.0s`):** chuẩn hóa `ear_base` (ML) & góc đầu chuẩn (Rule) |
| **`P`** | Bật / Tạm dừng đồng hồ **Adaptive Pomodoro** ngay trên HUD |
| **`V`** | Chuyển nóng mô hình **`v2b ↔ v2c`** giữ nguyên bộ đệm lịch sử `deque(maxlen=12)` |
| **`L`** / **`M`** | Bật/tắt điểm mốc MediaPipe (`L`) · Tắt/bật âm thanh cảnh báo (`M`) |
| **`R`** / **`Q`** | Reset cửa sổ `10s`, lịch sử `deque` và EMA (`R`) · Thoát (`Q` / `ESC`) |

### Xử lý sự cố thường gặp (Troubleshooting)
- **Lỗi `running scripts is disabled` khi kích hoạt `.venv` trên Windows PowerShell:** Chạy `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` rồi kích hoạt lại `.\.venv\Scripts\Activate.ps1`.
- **Cổng `8000` hoặc `8501` đang bị chiếm:** Chạy thủ công theo Cách B và đổi `--port 8001` / `--server.port 8502` (trên Web có thể chỉ định biến môi trường `$env:FOCUSGUARD_API_URL="http://127.0.0.1:8001"` trước khi chạy Streamlit).
- **Web báo *"Không thể kết nối Backend"*:** Đảm bảo Terminal 1 (`uvicorn`) đã in dòng `Application startup complete.` trước khi bấm dự đoán trên Streamlit.

---

## 2. Tổng quan Kiến trúc 3 Projects

Hệ thống phân loại **3 trạng thái tỉnh táo** ánh xạ từ thang đo buồn ngủ Karolinska (**KSS**, 9 bậc gốc) trong bộ dữ liệu thực tế **UTA-RLDD**, đóng gói theo kiến trúc tách lớp **3 Projects** trong cùng kho mã nguồn:

| Nhãn | Tên tiếng Anh | Ý nghĩa hiển thị trên hệ thống | Ngưỡng Risk $S \in [0, 2]$ (`v2b` / `v2c`) |
| :---: | :--- | :--- | :---: |
| **0** | `Focused / Alert` | **Tập trung – Tỉnh táo** | $S < 0.67$ (`< 0.725` ở `v2c`) |
| **1** | `Low Vigilant` | **Thiếu tập trung / Mệt mỏi sớm** | $0.67 \le S < 1.33$ (`0.725 – 1.265` ở `v2c`) |
| **2** | `Drowsy` | **Buồn ngủ** | $S \ge 1.33$ (`≥ 1.265` ở `v2c`) |

### Bản đồ Ánh xạ 3 Projects

| Thành phần Đồ án | Vai trò & Công nghệ | Mã nguồn & Artifacts chính |
| :--- | :--- | :--- |
| **Project 1 — Backend REST API** *(FastAPI, Uvicorn, Pydantic v2)* | Nạp sẵn `v2b`, `v2c` và MediaPipe vào RAM 1 lần qua `lifespan` (khóa `OMP_NUM_THREADS=1`), cung cấp **15 HTTP endpoints** (`JSON`, `multipart/form-data`, `VP80 WebM`, `MJPEG Live Stream`), kiểm tra hợp đồng tự động bằng **Pydantic v2** và tự sinh **Swagger UI** (`/docs`). | - [`src/api/main.py`](src/api/main.py), [`src/api/schemas.py`](src/api/schemas.py)<br>- [`src/api/model_registry.py`](src/api/model_registry.py), [`src/api/video_pipeline.py`](src/api/video_pipeline.py), [`src/api/live_webcam.py`](src/api/live_webcam.py)<br>- Artifacts: [`models/models_v2b/`](models/models_v2b/), [`models/models_v2c/`](models/models_v2c/) |
| **Project 2 — Frontend & Ứng dụng Sử dụng** *(Streamlit + OpenCV Desktop)* | **FocusGuard Study Companion** — Giao diện web tối giản 3 tab kết hợp Sidebar **Adaptive Pomodoro** (`@st.fragment` 1s), giao tiếp **100% qua HTTP/REST & MJPEG** tới Project 1 *(không nạp model ở Web UI)*; kèm Desktop Client OpenCV 30 FPS hỗ trợ cả `--api-url` lẫn chạy ngoại tuyến. | - Web UI: [`src/frontend/streamlit_app.py`](src/frontend/streamlit_app.py), [`.streamlit/config.toml`](.streamlit/config.toml)<br>- Desktop & Lõi app: [`src/app/webcam_app.py`](src/app/webcam_app.py), [`src/app/rule_engine.py`](src/app/rule_engine.py), [`src/app/calibrator.py`](src/app/calibrator.py), [`src/app/audio_alert.py`](src/app/audio_alert.py), [`src/app/pomodoro.py`](src/app/pomodoro.py), [`src/app/hud_renderer.py`](src/app/hud_renderer.py) |
| **Project 3 — Nghiên cứu & Huấn luyện** *(Jupyter Notebooks)* | Trích xuất đặc trưng MediaPipe Schema v2.0.0, kiểm toán dữ liệu mù nhãn (EDA), thí nghiệm Ablation Study, huấn luyện & chấm mù **Nested `5×4` Subject-Disjoint CV**, đóng gói model tối ưu (0 PyTorch). | - Trích xuất: [`notebooks/01_feature_extraction/`](notebooks/01_feature_extraction/)<br>- EDA & Cleaning: [`notebooks/02a_local_eda_and_cleaning.ipynb`](notebooks/02a_local_eda_and_cleaning.ipynb), [`scripts/prepare_clean_dataset.py`](scripts/prepare_clean_dataset.py)<br>- Training: [`02`](notebooks/02_cloud_model_training.ipynb) → [`02b`](notebooks/02b_causal_temporal_training.ipynb) → [`02c`](notebooks/02c_heterogeneous_ensemble.ipynb) |

---

## 3. Bộ dữ liệu UTA-RLDD & 6 Lớp Chống Rò rỉ Dữ liệu

### Quy mô & Cơ chế Đánh giá `Nested 5 × 4 Subject-Disjoint CV`
- **Nguồn dữ liệu:** **100% UTA-RLDD** (*Real-Life Drowsiness Dataset*), quay tự nhiên trước webcam/điện thoại trong nhà.
- **Quy mô sau làm sạch mù nhãn:** **`60` chủ thể độc lập**, **`178` video hợp lệ**, **`5,337` cửa sổ trượt 10 giây** cân bằng theo 3 mức KSS.
- **Tách 5 Folds chính thức theo chủ thể:** Mỗi fold gồm đúng **`12` người độc lập** (`"subject_disjoint_across_folds": true` kiểm toán tại [`data/dataset_audit_report.json`](data/dataset_audit_report.json)).

```text
60 người (5 Folds chính thức, mỗi Fold = 12 người hoàn toàn độc lập)
├── Vòng ngoài (Outer 5-Fold):
│     • 1 Fold (12 người)  ──► OUTER TEST (khóa kín hoàn toàn để chấm điểm mù)
│     • 4 Folds (48 người) ──► OUTER TRAIN
│           └── Vòng trong (Inner 4-Fold bên trong 48 người):
│                 • 3 Folds (36 người) ──► INNER TRAIN (huấn luyện mô hình)
│                 • 1 Fold  (12 người) ──► INNER VAL   (chọn siêu tham số, ngưỡng, trọng số Blend)
```

### 6 Lớp Chốt chặn Chống Rò rỉ Dữ liệu (*Zero Data Leakage*)
1. **Tách tuyệt đối theo người (`Subject-Disjoint`):** Toàn bộ clip của 1 `subject_id` nằm trọn trong 1 fold duy nhất.
2. **Chuỗi thời gian nhân quả 1 chiều (`Causal Temporal`):** Mọi thống kê trượt (`CT-08-Long`) và bộ lọc `EMA` tại thời điểm $t$ chỉ nhìn dữ liệu quá khứ $\le t$ trong cùng `clip_id`.
3. **Fit tham số chỉ trong `Inner Train/Val`:** Chuẩn hóa, tinh chỉnh siêu tham số, ngưỡng `ordinal_thresholds` và trọng số Blend (`71/3/26`) đều fit ở vòng trong, không chạm vào `Outer Test`.
4. **Làm sạch mù nhãn (`Label-Blind Cleaning`):** Script [`scripts/prepare_clean_dataset.py`](scripts/prepare_clean_dataset.py) chỉ lọc `NaN/Inf`, khử trùng lặp `(clip_id, window_index)` và áp ngưỡng `valid_frame_ratio >= 0.50`, tuyệt đối không nhìn cột `label`.
5. **Hiệu chuẩn mắt cục bộ về `REF_EAR = 0.280`:** Nhân tỷ lệ theo `ear_base` thu ở đầu phiên, không dùng thống kê toàn tập.
6. **Chống rò rỉ góc máy (`Zero Session Leakage`):** Loại bỏ góc đầu tĩnh (`pitch_mean`, `yaw_mean`, `roll_mean`) khỏi đầu vào ML để tránh học vẹt góc đặt camera.

---

## 4. Pipeline Xử lý Đầu-Cuối & Đặc trưng Chuỗi Thời gian

Toàn bộ hệ thống từ lúc trích xuất dữ liệu huấn luyện (Colab) đến lúc suy luận thực tế (FastAPI / Desktop App) gọi **duy nhất 1 lõi thuần NumPy** tại [`src/core/feature_extractor.py`](src/core/feature_extractor.py) (**Zero Train–Serve Skew**, sai lệch số học Batch vs Streaming đo được chỉ **$1.78 \times 10^{-15}$**).

```text
[1. ĐẦU VÀO]
  Webcam 30 FPS / Video Upload (.mp4, .avi, .mov, .mkv, .webm ≤ 100 MB) / Ảnh tĩnh ≤ 10 MB / JSON FS-08
        │
        ▼
[2. TRÍCH XUẤT KHUNG HÌNH — MediaPipe Face Landmarker (models/face_landmarker.task)]
  • 478 mốc khuôn mặt ──► EAR (mắt), MAR (viền môi trong), Gaze (đồng tử 468, 473)
  • Ma trận 3D 4×4    ──► 3 góc đầu Euler: Pitch, Yaw, Roll
  • 52 Blendshapes    ──► eyeBlinkLeft/Right, browDown, browInnerUp, mouthFrown
        │
        ▼
[3. HIỆU CHUẨN CÁ NHÂN 3 GIÂY — SessionCalibrator]
  • Nhánh ML:   Nhân tỷ lệ EAR về REF_EAR = 0.280 (bất biến giải phẫu mắt & góc đặt camera)
  • Nhánh Rule: Hiệu chuẩn cả EAR lẫn góc ngồi gốc (Pitch, Yaw, Roll) trong cùng phiên
        │
        ├────────────────────────────────────────────────────┐
        ▼ (Mỗi 0.5s — bắt mệt mỏi sinh lý tích lũy)          ▼ (Từng frame — bắt hành vi cấp tính)
[4A. NHÁNH MACHINE LEARNING (CT-08-Long)]             [4B. NHÁNH LUẬT HÌNH HỌC (R1..R4)]
  • Cửa sổ trượt 10.0s (Gatekeeper valid ≥ 50%)         • R1 (Đỏ):   Nhắm mắt > 1.5s (Hysteresis)
  • Đệm lịch sử deque(maxlen=12), cadence 20.0s         • R2 (Đỏ):   Cúi gục đầu pitch_cal < -20° > 1.5s
  • Mở rộng 8 FS-08 ──► 112 đặc trưng chuỗi thời gian   • R3 (Vàng): Ngáp viền môi trong MAR > 0.25 > 1.0s
  • Suy luận v2b (CatBoost) / v2c (Ensemble + 1D-CNN)   • R4 (Vàng): Quay mặt (|Yaw|>25°/Pitch>20°) hoặc mất mặt > 2.0s
  • Causal EMA ──► Risk Score S ∈ [0, 2]                             (chống rung _GraceTimer 0.25s + _distraction_timer)
        │                                                            │
        └─────────────────────────┬──────────────────────────────────┘
                                  ▼
[5. HỢP NHẤT LAI & PHẢN HỒI ĐẦU RA]  Final_Level = max(ML_Level, Rule_Level)
   ├── Giao diện (FastAPI → Streamlit): Luồng MJPEG 30 FPS / Video HUD VP80 WebM / Timeline Risk & Bảng Rule
   ├── Âm thanh (_GLOBAL_AUDIO_LOCK):   Còi ADAS 2.00s (Đỏ) · Nhắc tập trung R4 0.48s (Vàng) · Chuông Pomodoro ~3.3s
   └── Adaptive Pomodoro:               CONTINUE | MICRO_BREAK (20-20-20) | EARLY_BREAK (nghỉ 5–10 phút)
```

### Bộ 8 Đặc trưng Mắt Cốt lõi (`FS-08`) → `112` Chiều Chuỗi Thời gian (`CT-08-Long`)
- **8 đặc trưng cơ sở (`FS-08`):** `ear_mean`, `ear_std`, `ear_min`, `ear_p10`, `perclos`, `blink_rate`, `avg_closure_duration_sec`, `eye_blink_mean`.
- **Mở rộng `CT-08-Long` (bộ đệm `1–4 phút`, `deque(maxlen=12)` cách nhau `20.0s`):** `8` gốc + `96` thống kê trượt nhân quả (`mean`, `std` `ddof=0`, `max`, `min` qua `k = 3, 6, 12`) + `8` độ trượt xu hướng **`drift_3_12`** = **`112` đặc trưng**.

---

## 5. Kết quả Huấn luyện (`Nested 5×4 CV`) & Hiệu năng CPU

Toàn bộ mô hình được chấm mù trên **5 Official Subject-Disjoint Folds** (`60` người lạ hoàn toàn, `5,337` cửa sổ, `178` phiên clip; baseline đoán ngẫu nhiên 3 lớp = `33.3%`):

| Thế hệ Model | `10s` Win Acc | Causal EMA Acc | EMA Composite (`0.5·F1 + 0.5·QWK`) | Severe Err (`0↔2`, cả 3 lớp) | Session Clip Acc (`N=178`) | Clip `0 vs 2` ROC-AUC | Dung lượng | Độ trễ CPU `p50` (Colab / Local) | Thông lượng CLI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 04:** `LightGBM_ordinal` (`10s`) | `48.68%` | `51.70%` | `0.4818` | — | `51.12%` | `0.8652` | `1.51 MB` | `5.06 ms` / — | — |
| **Step 04b (`v2b` — Mặc định):** `CatBoost` 5-Fold | `52.45%` | `52.69%` *(α=0.55)* | `0.4962` | `8.00%` | **`57.30%`** | **`0.8793`** | **`676.4 KB`** | **`1.45 ms` / `5.65 ms`** | **`50.8 FPS`** |
| **Step 04c (`v2c` — Chuyển nóng):** Ensemble + 1D-CNN | **`52.52%`** | `52.65%` *(α=0.45)* | `0.4962` | **`7.01%`** *(6.85% Warm)* | `55.06%` | `0.8753` | `3.21 MB` | `9.31 ms` / `11.64 ms` | `50.1 FPS` |

- **`models/models_v2b` (Mặc định):** `5-Fold Soft-Voting` CatBoost (`676.4 KB`), tốc độ suy luận nhanh nhất và `Session Clip Acc` cao nhất (`57.30%`).
- **`models/models_v2c` (Chuyển nóng):** Tổ hợp **`71% CatBoost + 3% LightGBM + 26% Causal 1D-CNN`** (gập BatchNorm chạy bằng **NumPy thuần, 0 MB PyTorch**), giảm sai số nghiêm trọng `0 ↔ 2` xuống thấp nhất **`7.01%`**.

| Tiến hóa mô hình (`Step 04 → 04b → 04c`) | Ma trận nhầm lẫn & độ ổn định 5 Folds (`v2c`) | Mức độ đóng góp của đặc trưng (`v2b`) |
| :---: | :---: | :---: |
| ![Progression](models/models_v2c/training_figures/fig02c_step04_04b_04c_progression.png) | ![Confusion](models/models_v2c/training_figures/fig04c_winner_confusion_and_5folds.png) | ![Feature Importance](models/models_v2b/training_figures/fig06b_feature_importance.png) |

---

## 6. Đặc tả 15 REST API Endpoints & Luồng Frontend ↔ Backend

Hai tiến trình chạy tách lớp hoàn toàn: **Web UI Streamlit (`:8501`) không nạp mô hình hay MediaPipe** mà ủy thác 100% suy luận qua HTTP/REST & MJPEG tới **FastAPI (`:8000`)**.

```text
[Trình duyệt Web] ──► [Project 2: Streamlit (:8501)] ──HTTP REST / MJPEG──► [Project 1: FastAPI + Uvicorn (:8000)]
                         • Sidebar Adaptive Pomodoro (@st.fragment 1s)         • lifespan() nạp sẵn v2b, v2c, MediaPipe
                         • Tab 1: Live Webcam 30 FPS (MJPEG + Telemetry)       • OMP_NUM_THREADS=1 + stateless predict_seq()
                         • Tab 2: Phân tích video + HUD VP80 WebM              • LiveWebcamManager (luồng nền 30 FPS)
                         • Tab 3: Kiểm thử API (Sample Playground)             • Swagger UI (/docs) + Pydantic v2 Guard
```

### Danh mục Đầy đủ 15 HTTP Endpoints ([`src/api/main.py`](src/api/main.py))

| Nhóm | Method | Endpoint | Request → Response | Chức năng & Bảo vệ đầu vào |
| :--- | :---: | :--- | :--- | :--- |
| **System (4)** | `GET` | `/` | URL → `307 Redirect` | Chuyển hướng tự động sang Swagger UI (`/docs`). |
| | `GET` | `/health` | URL → `JSON` | Trạng thái máy chủ, danh sách model đã nạp, uptime. |
| | `GET` | `/models` | URL → `JSON` | Siêu dữ liệu kiến trúc và bảng kết quả CV của `v2b`, `v2c`. |
| | `GET` | `/samples` | URL → `JSON` | 3 mẫu UTA-RLDD thực tế (`Alert / Low Vigilant / Drowsy`) kèm 11 cửa sổ lịch sử. |
| **Prediction (4)** | `POST` | `/predict/sample` | `JSON` → `JSON` | Suy luận `FS-08` + `history` (`0..11`) + `v2b/v2c`; sai miền trả `HTTP 422`. |
| | `POST` | `/analyze/frame` | `Multipart` → `JSON` | Kiểm tra hình học 1 ảnh tĩnh (`≤ 10 MB`); ảnh lỗi/quá cỡ trả `400`/`413`. |
| | `POST` | `/predict/video` | `Multipart` → `JSON` | Phân tích video (`≤ 100 MB`), trả timeline Risk, `%` 3 trạng thái, bảng Rule & link HUD WebM. |
| | `GET` | `/videos/hud/{video_name}` | URL → `video/webm` | Phát/tải video HUD **VP80 WebM** *(khóa regex `^[a-f0-9]{12}\.webm$` chống path traversal)*. |
| **Pomodoro (2)** | `POST` | `/pomodoro/recommend` | `JSON` → `JSON` | Đề xuất `CONTINUE`, `MICRO_BREAK` hoặc `EARLY_BREAK` theo Risk Score & thời gian học. |
| | `POST` | `/pomodoro/chime` | `JSON` → `JSON` | Phát chuông báo WAV 16-bit PCM (`break_start`, `work_start`, `urgent_break`). |
| **Live Webcam (5)** | `GET` | `/webcam/status` | URL → `JSON` | Đọc 35 trường telemetry thời gian thực (FPS, EAR, Pose, Risk Score, Rule alert). |
| | `POST` | `/webcam/start` | `JSON` → `JSON` | Khởi động luồng Live Webcam 30 FPS theo thiết bị và mô hình chọn. |
| | `POST` | `/webcam/stop` | URL → `JSON` | Dừng luồng Live Webcam và giải phóng thiết bị camera an toàn. |
| | `POST` | `/webcam/control` | `JSON` → `JSON` | Điều khiển nóng: `calibrate`, `swap_model`, `toggle_landmarks`, `toggle_mute`, `toggle_hud`, `reset`. |
| | `GET` | `/webcam/stream` | URL → `MJPEG` | Luồng hình ảnh `multipart/x-mixed-replace` 30 FPS trực tiếp về trình duyệt. |

<details>
<summary>Ví dụ gọi thử nhanh <code>POST /predict/sample</code> bằng PowerShell</summary>

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict/sample" -ContentType "application/json" -Body '{
  "sample": {
    "ear_mean": 0.2641, "ear_std": 0.0324, "ear_min": 0.1083, "ear_p10": 0.2222,
    "perclos": 0.0736, "blink_rate": 4.995, "avg_closure_duration_sec": 0.227, "eye_blink_mean": 0.1501
  },
  "history": [],
  "model_version": "v2b"
}'
```
</details>

---

## 7. Cấu trúc Thư mục & Bộ Kiểm thử Tự động (3 Tầng)

```text
ML_Study/
├── README.md                              # Tài liệu tổng quan, kỹ thuật & hướng dẫn tự chạy
├── requirements.txt                       # Thư viện Python cho Backend, Frontend, App & Notebooks
├── .streamlit/config.toml                 # Theme sáng (#2563EB, #F8FAFC) & giới hạn upload 100 MB
├── src/
│   ├── core/
│   │   └── feature_extractor.py           # Lõi trích xuất 20 đặc trưng Schema v2.0.0 (Zero Train–Serve Skew)
│   ├── api/                               # [PROJECT 1] FastAPI Backend REST API
│   │   ├── main.py                        # lifespan() nạp v2b/v2c & 15 HTTP endpoints
│   │   ├── schemas.py                     # Hợp đồng Pydantic v2 + nhãn tiếng Việt & ví dụ Swagger
│   │   ├── model_registry.py              # Suy luận phi trạng thái & rút 3 mẫu thực tế UTA-RLDD
│   │   ├── video_pipeline.py              # Pipeline phân tích video cô lập request + xuất VP80 WebM HUD
│   │   └── live_webcam.py                 # LiveWebcamManager 30 FPS & luồng MJPEG
│   ├── frontend/                          # [PROJECT 2] Web UI
│   │   └── streamlit_app.py               # Giao diện FocusGuard 3 Tab + Sidebar Adaptive Pomodoro
│   └── app/                               # [PROJECT 2 Bổ trợ] Lõi ứng dụng thời gian thực & Desktop 30 FPS
│       ├── model_loader.py                # Nạp v2b/v2c, Pure-NumPy 1D-CNN, deque cadence 20s
│       ├── pomodoro.py                    # Logic Adaptive Pomodoro & kiểm tra tỷ lệ <= 20%
│       ├── calibrator.py                  # Hiệu chuẩn 3s tách riêng ML (EAR) & Rule (Pose)
│       ├── rule_engine.py                 # Luật R1..R4 (_GraceTimer 0.25s, _distraction_timer)
│       ├── audio_alert.py                 # Còi ADAS 2.0s, nhắc tập trung R4 0.48s, chuông Pomodoro 3.3s
│       ├── hud_renderer.py                # HUD OpenCV 4 vùng & render_clean có pill cảnh báo
│       └── webcam_app.py                  # Desktop Client 30 FPS (hỗ trợ --api-url & offline)
├── scripts/
│   ├── run_demo.ps1                       # Khởi chạy FastAPI + Streamlit bằng 1 lệnh trên Windows
│   ├── verify_api_and_ui.py               # [Tầng 3] Kiểm thử tích hợp 8 nhóm (9 hạng mục) Project 1 + 2
│   ├── verify_phase5_app.py               # [Tầng 2] Kiểm thử hồi quy 6 hạng mục Desktop App & Parity số học
│   ├── test_extractor_local.py            # [Tầng 1] Kiểm thử toán học 6 hạng mục Schema v2
│   └── prepare_clean_dataset.py           # Hợp nhất & làm sạch mù nhãn dữ liệu UTA-RLDD
├── notebooks/                             # [PROJECT 3] 6 Jupyter Notebooks (đã lưu sẵn 100% output & biểu đồ inline)
│   ├── 01_feature_extraction/             # Sanity check (6/6 cells) & trích xuất toàn tập UTA-RLDD (6/6 cells)
│   ├── 02a_local_eda_and_cleaning.ipynb   # Kiểm toán dữ liệu & 7 biểu đồ EDA (8/8 cells, chạy cục bộ)
│   ├── 02_cloud_model_training.ipynb      # Step 04: Baseline 10s & Ablation A/B/C (9/9 cells)
│   ├── 02b_causal_temporal_training.ipynb # Step 04b: Causal Multi-Window + CatBoost v2b (10/10 cells)
│   └── 02c_heterogeneous_ensemble.ipynb   # Step 04c: Heterogeneous Blend + Pure-NumPy 1D-CNN v2c (9/9 cells)
├── data/
│   ├── dataset_features_cleaned.csv       # 5,337 cửa sổ sạch sau Gatekeeper (dùng cho /samples & training)
│   ├── dataset_audit_report.json          # Báo cáo kiểm toán toàn vẹn & Subject-Disjoint
│   └── raw_batches/                       # Dữ liệu trích xuất gốc 10 parts UTA-RLDD (phục vụ tái lập)
└── models/
    ├── face_landmarker.task               # Asset MediaPipe FaceLandmarker đóng gói sẵn (offline)
    ├── models_v2/                         # Artifacts + 6 biểu đồ Step 04
    ├── models_v2b/                        # Production Default (676.4 KB) + 6 biểu đồ Step 04b
    └── models_v2c/                        # Heterogeneous Option (3.21 MB) + 5 biểu đồ Step 04c
```

### Chạy 3 Bộ Kiểm thử Tự động (100% PASS, không cần Webcam vật lý)
```powershell
# Tầng 1 (6/6 PASS): Kiểm thử toán học lõi trích xuất Schema v2
python scripts/test_extractor_local.py --mode synthetic

# Tầng 2 (6/6 PASS): Kiểm thử hồi quy Desktop App, Parity Batch–Streaming (1.78e-15), R1..R4 & âm thanh
python scripts/verify_phase5_app.py

# Tầng 3 (8/8 nhóm PASS): Kiểm thử tích hợp FastAPI (422/413/400) + Video HUD + Live MJPEG + Streamlit AppTest
python scripts/verify_api_and_ui.py
```
