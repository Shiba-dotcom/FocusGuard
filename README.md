# FocusGuard V2 — Hệ thống Giám sát Tập trung & Adaptive Pomodoro Thời gian thực

**FocusGuard V2** là hệ thống thị giác máy tính kết hợp học máy chuỗi thời gian chạy hoàn toàn trên **CPU** (không cần PyTorch khi triển khai), giúp phát hiện sớm trạng thái thiếu tập trung, mệt mỏi và buồn ngủ qua webcam học tập/làm việc thông thường, đồng thời tự động điều chỉnh lịch **Adaptive Pomodoro** và phát cảnh báo âm thanh đa tầng.

---

## 1. Tổng quan & Bản đồ Ánh xạ 3 Projects

Hệ thống được xây dựng trên bộ dữ liệu thực tế **UTA-RLDD** với **3 mức trạng thái sinh lý theo thang KSS** và đóng gói trọn vẹn theo kiến trúc **3 Projects** tách biệt trong cùng một repository:

| Nhãn | Tên tiếng Anh | Ý nghĩa tiếng Việt hiển thị trên hệ thống | Ngưỡng Risk $S \in [0, 2]$ (`v2b` / `v2c`) |
| :---: | :--- | :--- | :---: |
| **0** | `Focused / Alert` | **Tập trung – Tỉnh táo** | $S < 0.67$ (`0.725` ở `v2c`) |
| **1** | `Low Vigilant` | **Thiếu tập trung / Mệt mỏi sớm** | $0.67 \le S < 1.33$ (`[0.725, 1.265)` ở `v2c`) |
| **2** | `Drowsy` | **Buồn ngủ** | $S \ge 1.33$ (`1.265` ở `v2c`) |

### Bản đồ 3 Projects

| Thành phần Đồ án | Vai trò & Công nghệ | Mã nguồn & Artifacts chính |
| :--- | :--- | :--- |
| **Project 1 — Backend REST API** *(FastAPI, Python)* | Nạp sẵn model `v2b`/`v2c` trong RAM (`lifespan`), cung cấp 13 HTTP endpoints (`JSON`, `multipart/form-data`, `WebM`, `MJPEG Live Stream`), kiểm tra hợp đồng đầu vào bằng **Pydantic v2** và tự sinh **Swagger UI** (`/docs`). | - [`src/api/main.py`](src/api/main.py), [`src/api/schemas.py`](src/api/schemas.py)<br>- [`src/api/model_registry.py`](src/api/model_registry.py), [`src/api/video_pipeline.py`](src/api/video_pipeline.py), [`src/api/live_webcam.py`](src/api/live_webcam.py)<br>- Artifacts: [`models/models_v2b/`](models/models_v2b/), [`models/models_v2c/`](models/models_v2c/) |
| **Project 2 — Frontend / Ứng dụng Sử dụng** *(Streamlit + Desktop)* | **FocusGuard Study Companion** — Giao diện web tối giản 3 tab kết hợp đồng hồ **Adaptive Pomodoro**, giao tiếp **100% qua HTTP** tới Project 1 *(kèm Desktop Client OpenCV 30 FPS hỗ trợ `--api-url`)*. | - Web UI: [`src/frontend/streamlit_app.py`](src/frontend/streamlit_app.py), [`.streamlit/config.toml`](.streamlit/config.toml)<br>- Desktop & Lõi app: [`src/app/webcam_app.py`](src/app/webcam_app.py), [`src/app/rule_engine.py`](src/app/rule_engine.py), [`src/app/audio_alert.py`](src/app/audio_alert.py), [`src/app/pomodoro.py`](src/app/pomodoro.py) |
| **Project 3 — Nghiên cứu & Huấn luyện** *(Jupyter Notebooks)* | Trích xuất đặc trưng MediaPipe Schema v2, kiểm toán dữ liệu mù nhãn (EDA), thí nghiệm Ablation Study, huấn luyện & chấm mù **Nested `5×4` Subject-Disjoint CV**, xuất model tối ưu. | - Trích xuất: [`notebooks/01_feature_extraction/`](notebooks/01_feature_extraction/)<br>- EDA & Cleaning: [`notebooks/02a_local_eda_and_cleaning.ipynb`](notebooks/02a_local_eda_and_cleaning.ipynb), [`scripts/prepare_clean_dataset.py`](scripts/prepare_clean_dataset.py)<br>- Training: [`02`](notebooks/02_cloud_model_training.ipynb) → [`02b`](notebooks/02b_causal_temporal_training.ipynb) → [`02c`](notebooks/02c_heterogeneous_ensemble.ipynb) |

---

## 2. Bộ dữ liệu (UTA-RLDD) & Cơ chế Chống rò rỉ dữ liệu (*Zero Data Leakage*)

### 2.1. Quy mô & Đặc điểm Dataset
- **Nguồn dữ liệu:** **100% UTA-RLDD** (*Real-Life Drowsiness Dataset*), quay tự nhiên trước webcam/điện thoại (không dùng ảnh diễn giả tạo).
- **Quy mô thực tế sau làm sạch:** **`60` người tham gia**, **`178` video gốc**, trích xuất thành **`5,337` cửa sổ trượt 10 giây** cân bằng theo 3 mức KSS (`0 - Alert`, `1 - Low Vigilant`, `2 - Drowsy`).
- **Tách 5 Folds chính thức theo chủ thể:** Mỗi fold gồm đúng **`12` người độc lập** (`Fold 1..5`, kiểm toán tại [`data/dataset_audit_report.json`](data/dataset_audit_report.json) với `"subject_disjoint_across_folds": true`).

### 2.2. Đánh giá bằng `Nested 5 × 4 Subject-Disjoint Cross-Validation`
Thay vì chỉ cắt 1 nhát `Train/Test` cố định (dễ may rủi khi chỉ có 60 người) hoặc chia ngẫu nhiên theo dòng (gây rò rỉ danh tính), đồ án đánh giá trên **đủ cả 3 vai trò `Train / Val / Test`** theo cơ chế **Nested `5 × 4` CV**:

```text
60 người (5 Folds chính thức, mỗi Fold = 12 người hoàn toàn độc lập)
│
├── Vòng ngoài (Outer 5-Fold):
│     • 1 Fold (12 người)  ──► OUTER TEST (khóa kín hoàn toàn để chấm điểm mù)
│     • 4 Folds (48 người) ──► OUTER TRAIN
│           │
│           └── Vòng trong (Inner 4-Fold bên trong 48 người):
│                 • 3 Folds (36 người) ──► INNER TRAIN (huấn luyện mô hình)
│                 • 1 Fold  (12 người) ──► INNER VAL   (chọn siêu tham số, ngưỡng, trọng số Blend)
```

Sau **5 vòng ngoài × 4 vòng trong = 20 lượt thi thử nội bộ**, toàn bộ **60 người (`5,337` cửa sổ)** đều lần lượt được chấm mù đúng 1 lần trên `Outer Test` mà không hề bị rò rỉ từ bước tinh chỉnh siêu tham số hay chọn ngưỡng. Khi đóng gói phục vụ thực tế (`models_v2b`, `models_v2c`), mô hình kết hợp **5-Fold Soft-Voting** để tận dụng tri thức từ cả 5 folds.

### 2.3. 6 Lớp Chốt chặn Chống rò rỉ dữ liệu (*Zero Data Leakage*)
1. **Tách tuyệt đối theo người (`Subject-Disjoint`):** Toàn bộ các clip của 1 `subject_id` luôn nằm trọn trong 1 fold duy nhất; không bao giờ chia ngẫu nhiên theo cửa sổ 10s.
2. **Chuỗi thời gian nhân quả 1 chiều (`Causal Temporal`):** Mọi thống kê trượt (`CT-08-Long`) và bộ lọc `EMA` tại thời điểm $t$ chỉ nhìn dữ liệu quá khứ $\le t$ trong phạm vi cùng `clip_id`.
3. **Fit tham số chỉ trong `Inner Train/Val`:** Mọi bước chuẩn hóa, chọn ngưỡng `ordinal_thresholds` và trọng số Ensemble (`71/3/26`) đều fit trong vòng trong, không chạm vào `Outer Test`.
4. **Làm sạch mù nhãn (`Label-Blind Cleaning`):** Script [`scripts/prepare_clean_dataset.py`](scripts/prepare_clean_dataset.py) chỉ lọc `NaN/Inf`, khử trùng lặp `(clip_id, window_index)` và áp ngưỡng kỹ thuật `valid_frame_ratio >= 0.50`, tuyệt đối không nhìn cột `label`.
5. **Hiệu chuẩn mắt cục bộ về `REF_EAR = 0.280`:** Chuẩn hóa độ mở mắt theo `ear_base` thu ở trạng thái mở mắt đầu phiên, không dùng thống kê toàn tập.
6. **Chống rò rỉ phiên quay (`Zero Session Leakage`):** Loại bỏ góc đầu tĩnh (`pitch_mean`, `yaw_mean`, `roll_mean`) khỏi đầu vào ML vì mỗi video UTA-RLDD đặt camera ở một góc khác nhau; nếu giữ lại mô hình sẽ học vẹt góc máy.

---

## 3. Pipeline Xử lý Đầu-Cuối & Đặc trưng Hành vi

Toàn bộ hệ thống từ lúc trích xuất dữ liệu huấn luyện (Colab) đến lúc suy luận thực tế (FastAPI / Desktop App) đều gọi **duy nhất 1 lõi trích xuất thuần NumPy** tại [`src/core/feature_extractor.py`](src/core/feature_extractor.py) (**Zero Train–Serve Skew**).

### 3.1. Sơ đồ Pipeline 5 Chặng

```text
[1. ĐẦU VÀO]
  Webcam 30 FPS / Video Upload (.mp4, .avi, .mov, .mkv, .webm) / Video UTA-RLDD
        │
        ▼
[2. TRÍCH XUẤT TỪNG FRAME — MediaPipe Face Landmarker (models/face_landmarker.task)]
  • 478 điểm mốc khuôn mặt ──► EAR (mắt), MAR (viền môi trong), Gaze (đồng tử 468, 473)
  • Ma trận biến đổi 3D 4×4 ──► 3 góc đầu Euler: Pitch, Yaw, Roll
  • 52 Blendshapes          ──► eyeBlinkLeft/Right, browDown, browInnerUp, mouthFrown
        │
        ▼
[3. HIỆU CHUẨN CÁ NHÂN 3 GIÂY — SessionCalibrator]
  • Nhánh ML:   Chuẩn hóa tỷ lệ EAR về REF_EAR = 0.280 (giữ nguyên bất biến góc máy)
  • Nhánh Rule: Hiệu chuẩn cả EAR và góc ngồi gốc (Pitch, Yaw, Roll) trong cùng phiên
        │
        ├────────────────────────────────────────────────────┐
        ▼ (Mỗi 0.5s — bắt mệt mỏi sinh lý tích lũy)          ▼ (Từng frame — bắt hành vi cấp tính)
[4A. NHÁNH MACHINE LEARNING (CT-08-Long)]             [4B. NHÁNH RULE HÌNH HỌC (R1..R4)]
  • Cửa sổ trượt 10.0s (Gatekeeper valid >= 50%)        • R1 (Đỏ):   Nhắm mắt > 1.5s (có Hysteresis)
  • Bộ đệm lịch sử deque(maxlen=12), cadence 20.0s      • R2 (Đỏ):   Cúi gục đầu pitch_cal < -20° > 1.5s
  • Mở rộng 8 FS-08 ──► 112 đặc trưng chuỗi thời gian   • R3 (Vàng): Ngáp rõ MAR > 0.25 liên tục > 1.0s
  • Suy luận v2b (CatBoost) hoặc v2c (Ensemble+CNN)     • R4 (Vàng): Quay mặt (|Yaw|>25°/Pitch>20°)
  • Làm mượt EMA ──► Risk Score S ∈ [0, 2]                           hoặc mất mặt FACE LOST > 2.0s
        │                                                            (chống rung bằng Grace 0.25s + _distraction_timer)
        └─────────────────────────┬──────────────────────────┘
                                  ▼
[5. HỢP NHẤT HYBRID & PHẢN HỒI ĐẦU RA]
  Final Level = max(ML_level, Rule_level)
   ├── Giao diện (FastAPI → Streamlit): Luồng MJPEG / Video HUD WebM / Risk Score & Cảnh báo R4
   ├── Âm thanh (AsyncAudioAlerter):    Còi ADAS 2.00s (Đỏ) · Nhắc tập trung 0.48s (R4) · Chuông Pomodoro ~3.3s
   └── Adaptive Pomodoro:               CONTINUE | MICRO_BREAK (20-20-20) | EARLY_BREAK (nghỉ 5–10 phút)
```

### 3.2. Bộ 8 Đặc trưng Gốc (`FS-08`) & Mở rộng Chuỗi Thời gian `112` Chiều (`CT-08-Long`)

Từ `20` đặc trưng hành vi trích xuất ban đầu, qua **Ablation Study** hệ thống chọn ra **8 đặc trưng mắt cốt lõi (`FS-08`)** cho nhánh ML để tránh nhiễu khi nói chuyện và triệt tiêu rò rỉ góc đặt camera:

| STT | Tên đặc trưng (`FS-08`) | Ý nghĩa sinh lý trên cửa sổ `10 giây` |
| :---: | :--- | :--- |
| 1 | `ear_mean` | Độ mở mắt trung bình đã hiệu chuẩn (tỉnh táo `~0.25–0.30`; sụp mí tụt thấp) |
| 2 | `ear_std` | Độ lệch chuẩn EAR (mắt mở đều thì nhỏ; lim dim rồi giật mở to thì tăng) |
| 3 | `ear_min` | Độ mở mắt nhỏ nhất quan sát được trong 10 giây |
| 4 | `ear_p10` | Phân vị `10%` thấp nhất của EAR (ổn định, ít nhiễu hơn `ear_min`) |
| 5 | `perclos` | Tỷ lệ thời gian mắt ở trạng thái nhắm `[0..1]` — chỉ báo buồn ngủ chuẩn quốc tế |
| 6 | `blink_rate` | Tần suất chớp mắt nhanh trong 10 giây (tách biệt với nhắm mắt kéo dài) |
| 7 | `avg_closure_duration_sec` | Thời lượng trung bình mỗi lần nhắm mắt (giây) |
| 8 | `eye_blink_mean` | Điểm xác suất nhắm mắt trung bình từ Blendshape của MediaPipe `[0..1]` |

Khi đưa vào mô hình, bộ đệm lịch sử nhân quả `deque(maxlen=12)` (lưu các mốc cách nhau `20.0s`, đại diện `1–4 phút` gần nhất) tự động mở rộng 8 đặc trưng này thành **`112` đặc trưng `CT-08-Long`**:
- `8` giá trị cửa sổ 10s hiện tại.
- `96` thống kê trượt nhân quả (`mean`, `std` với `ddof=0`, `max`, `min`, `min_periods=1`) qua 3 tầm nhìn `k = 3, 6, 12` (`8 × 4 × 3 = 96`).
- `8` đặc trưng độ trượt xu hướng **`drift_3_12`** (so sánh trung bình 3 mốc gần nhất với 12 mốc gần nhất) giúp mô hình phát hiện mắt đang sụp dần theo thời gian.

### 3.3. Cơ chế Chống báo giả & Âm thanh Đa tầng Không chồng chéo
- **Đọc to / Nói chuyện không bị quy nhầm là ngáp:** Luật `R3` đo trên **viền môi trong (`INNER_LIP`)** và yêu cầu `MAR > 0.25` **giữ liên tục > 1.0 giây** (nói chuyện đóng mở nhanh theo âm tiết nên bộ đếm tự reset); ML không dùng `MAR`; ngoài ra hỗ trợ chỉnh `--yawn-mar` qua CLI.
- **Quay trái/phải góc lớn hay rời bàn học (`R4`):** Dùng `_GraceTimer(0.25s)` cho cả `_away_timer`, `_lost_timer` và `_distraction_timer` nối tiếp giữa `LOOKING AWAY` → `FACE LOST` để không bị mất đếm khi rớt landmark 1–2 frame lúc quay đầu.
- **Âm thanh tách biệt & khóa `_GLOBAL_AUDIO_LOCK` ([`src/app/audio_alert.py`](src/app/audio_alert.py)):**
  - **Còi buồn ngủ ADAS (`build_drowsy_alarm_wav`):** `2.00s` (`2400/2700 Hz` đa hài, ~96% PCM, `cooldown = 3.5s` trên Live Webcam / `5.0s` trên CLI).
  - **Nhắc tập trung R4 (`build_attention_reminder_wav`):** `0.48s` (2 nốt giáng `1568 Hz → 1175 Hz`, `attention_cooldown = 6.0s`, không ghi đè còi ADAS).
  - **Chuông Pomodoro (`build_bell_chime_wav`):** `3.30s` (`break_start`) / `3.25s` (`work_start`), tổng hợp WAV PCM trong bộ nhớ phát qua `winsound.PlaySound(..., SND_MEMORY)`.

---

## 4. Kết quả Huấn luyện (`Nested 5×4 CV`) & Phân tích Sai số

Tất cả mô hình đều được chấm mù trên **5 Official Subject-Disjoint Folds** (`60` người lạ hoàn toàn, `5,337` cửa sổ, `178` phiên clip):

| Thế hệ Model | `10s` Win Acc | Causal EMA Acc | EMA Composite (`0.5·F1 + 0.5·QWK`) | EMA Severe Err (`0↔2`) | Session Clip Acc (`N=178`) | Clip `0 vs 2` ROC-AUC | Độ trễ CPU `p50` (Colab) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 04:** `LightGBM_ordinal` (`10s` đơn lẻ) | `48.68%` | `51.70%` | `0.4818` | — | `51.12%` | `0.8652` | `5.06 ms` |
| **Step 04b (`v2b`):** `CatBoost_multiclass` (`CT-08-Long`) | `52.45%` | `52.45%` *(52.69% ở `α=0.55`)* | `0.4938` *(0.4962 ở `α=0.55`)* | `8.00%` | **`57.30%`** | **`0.8793`** | **`1.45 ms`** |
| **Step 04c (`v2c`):** `Heterogeneous Ensemble` (`CT-08-Long`) | **`52.52%`** | `52.54%` *(52.65% ở `α=0.45`)* | `0.4937` *(0.4962 ở `α=0.45`)* | **`7.01%`** *(6.85% Warm)* | `55.06%` | `0.8753` | `9.31 ms` |

- **`models/models_v2b` (Mặc định):** `5-Fold Soft-Voting` CatBoost (`693 KB`), `EMA α = 0.55` trên vector xác suất `[P0, P1, P2]`, tốc độ cao nhất (`~1.45–2.8 ms` CPU) và `Clip Acc` cao nhất (`57.30%`).
- **`models/models_v2c` (Chuyển nóng):** Kết hợp **`71% CatBoost + 3% LightGBM + 26% Causal 1D-CNN`** (gập BatchNorm chạy bằng **NumPy thuần**, `0 PyTorch`), `EMA α = 0.45` trên điểm rủi ro liên tục $S \in [0, 2]$, cắt ngưỡng `[0.725, 1.265]`, giảm **sai số nghiêm trọng `0 ↔ 2`** xuống thấp nhất **`7.01%`**.

### Biểu đồ Thực nghiệm Tiêu biểu

| Tiến hóa mô hình (`Step 04 → 04b → 04c`) | Ma trận nhầm lẫn & độ ổn định 5 Folds (`v2c`) | Mức độ đóng góp của đặc trưng (`v2b`) |
| :---: | :---: | :---: |
| ![Progression](models/models_v2c/training_figures/fig02c_step04_04b_04c_progression.png) | ![Confusion](models/models_v2c/training_figures/fig04c_winner_confusion_and_5folds.png) | ![Feature Importance](models/models_v2b/training_figures/fig06b_feature_importance.png) |

### Phân tích Sai số (*Error Analysis*) & Ảnh hưởng Môi trường
1. **Vì sao có dao động nhẹ giữa Lớp 1 (`Low Vigilant`) và Lớp 2 (`Drowsy`)?**
   - Thang KSS là trạng thái sinh lý chuyển tiếp liên tục nên đặc trưng mắt giữa lớp 1 và lớp 2 giao thoa mạnh (nhìn rõ trên Confusion Matrix). Tuy nhiên mô hình phân tách cực tốt hai thái cực **`0 vs 2` (ROC-AUC `0.8793`, lỗi nghiêm trọng `0 ↔ 2` chỉ `7.01%`)**, còn sai số chủ yếu là **sai số kề (`1 ↔ 2`)** — đều nằm trong vùng cảnh báo. Trên các video demo ngắn `< 1 phút`, lịch sử `1–4 phút` chưa đầy (*Cold Start*) nên tầng **Rule hình học** đóng vai trò chốt chặn các pha nhắm mắt/gục đầu cấp tính.
2. **Ảnh hưởng của Ánh sáng & Kính cận:**
   - Ánh sáng ngược lưng, quá tối hoặc lóa trắng trên tròng kính làm giảm độ tương phản vùng mí mắt ở bước MediaPipe. Hệ thống khắc phục bằng **Hiệu chuẩn 3s tại chỗ**, dùng song song `EAR + eyeBlink` với độ trễ Hysteresis, cổng Gatekeeper giữ trạng thái khi `valid < 50%` và bộ lọc EMA.
   - *Hướng phát triển tương lai:* Bổ sung cân bằng sáng cục bộ **CLAHE** ở điều kiện thiếu sáng và sử dụng camera **hồng ngoại (IR)** cho môi trường học đêm.

---

## 5. Kiến trúc Backend (FastAPI) & Frontend (Streamlit)

Hai thành phần chạy thành **2 tiến trình độc lập**, Frontend hoàn toàn không import mô hình ML hay MediaPipe mà gọi 100% qua HTTP:

```text
[Trình duyệt Web] ──► [Project 2: Streamlit (:8501)] ──HTTP REST/MJPEG──► [Project 1: FastAPI + Uvicorn (:8000)]
                         • Sidebar Adaptive Pomodoro (@fragment 1s)          • Lifespan nạp sẵn v2b, v2c, MediaPipe
                         • Tab 1: Giám sát trực tiếp (Live MJPEG)            • Thread-safe stateless predict_seq()
                         • Tab 2: Phân tích video + HUD WebM                 • LiveWebcamManager (daemon 30 FPS)
                         • Tab 3: Kiểm thử API (Sample Playground)           • Swagger UI (/docs) + Pydantic v2
```

### Danh sách REST API Endpoints ([`src/api/main.py`](src/api/main.py))

| Method | Endpoint | Request → Response | Chức năng |
| :---: | :--- | :--- | :--- |
| `GET` | `/health`, `/models`, `/samples` | URL → `JSON` | Kiểm tra trạng thái server, thông số CV của `v2b`/`v2c` và 3 mẫu thực tế kèm 11 cửa sổ lịch sử. |
| `POST` | `/predict/sample` | `JSON` → `JSON` | **Endpoint trọng tâm:** nhận mẫu `FS-08` + `history` (0..11) + `v2b/v2c`, trả nhãn, `risk_score`, xác suất và `latency_ms` *(sai miền trả HTTP `422`)*. |
| `POST` | `/analyze/frame` | `multipart/form-data` → `JSON` | Kiểm tra hình học tức thời (`EAR`, `MAR`, `Pitch/Yaw/Roll`) trên 1 ảnh tĩnh (`<= 10 MB`). |
| `POST` | `/predict/video` | `multipart/form-data` → `JSON` | Nhận video buổi học (`<= 100 MB`), chạy `CT-08-Long` + `RuleEngine`, trả timeline `risk_score`, % tập trung, bảng Rule và link video HUD. |
| `GET` | `/videos/hud/{video_name}` | URL → `video/webm` | Phát/tải trực tiếp file video phủ lớp HUD AI mã hóa **VP80 WebM** tương thích trình duyệt. |
| `POST` | `/pomodoro/recommend` | `JSON` → `JSON` | Trả khuyến nghị `CONTINUE`, `MICRO_BREAK` hoặc `EARLY_BREAK` *(kiểm tra cuối phiên theo tỷ lệ `<= 20%` thời lượng)*. |
| `POST` | `/pomodoro/chime` | `JSON` → `JSON` | Kích hoạt phát chuông báo WAV (`break_start`, `work_start`, `urgent_break`) không chồng âm. |
| `POST` / `GET` | `/webcam/start`, `/stop`, `/control`, `/status`, `/stream` | `JSON` / URL → `JSON` / `MJPEG` | Điều khiển luồng Live Webcam 30 FPS (`calibrate`, `swap_model`, `toggle_landmarks`, `toggle_mute`, `toggle_hud`, `reset`) và phát trực tiếp `multipart/x-mixed-replace`. |

> **Swagger UI (`http://127.0.0.1:8000/docs`):** Tự động sinh từ OpenAPI + Pydantic v2, tích hợp sẵn dữ liệu mẫu thực tế UTA-RLDD để kiểm thử trực tiếp mọi API (và minh họa kiểm tra lỗi HTTP `400/413/422`) độc lập với giao diện Web.

### Giao diện Frontend Streamlit (`src/frontend/streamlit_app.py`)
- **Thiết kế tối giản chuẩn SaaS:** Theme sáng (`#2563EB`), `0%` Unicode emoji, sử dụng `@st.fragment(run_every="1s")` để cập nhật mượt đồng hồ **Adaptive Pomodoro** ở Sidebar và telemetry bên dưới webcam mà **không làm giật khung hình Live MJPEG**.
- **Ví dụ gọi nhanh `POST /predict/sample` bằng PowerShell:**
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

---

## 6. Hướng dẫn Khởi chạy Nhanh & Desktop Client 30 FPS

### Bước 1: Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### Bước 2: Chạy Web Demo (Backend FastAPI + Frontend Streamlit)
```powershell
# Cách 1: Chạy đồng thời cả 2 server bằng 1 lệnh
powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1

# Cách 2: Mở 2 cửa sổ terminal riêng biệt
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
python -m streamlit run src/frontend/streamlit_app.py --server.headless true --server.port 8501
```
- **Giao diện Web FocusGuard (Project 2):** `http://localhost:8501`
- **Tài liệu & Test API Swagger UI (Project 1):** `http://127.0.0.1:8000/docs`

### Tùy chọn: Chạy Desktop Client 30 FPS (`src/app/webcam_app.py`)
```powershell
# Kết nối tới FastAPI Backend + bật sẵn Pomodoro trên HUD
python -m src.app.webcam_app --api-url http://127.0.0.1:8000 --pomodoro --pomodoro-work 25 --pomodoro-break 5

# Chạy offline độc lập (tự động fallback nếu chưa bật API server)
python -m src.app.webcam_app
```

| Phím | Chức năng trên cửa sổ HUD 30 FPS |
| :---: | :--- |
| **`C`** | **Hiệu chuẩn cá nhân (`3.0s`)**: chuẩn hóa `ear_base` (ML) & góc đầu chuẩn (Rule) |
| **`P`** | Bật / Tạm dừng đồng hồ **Adaptive Pomodoro** ngay trên HUD |
| **`V`** | Chuyển nóng mô hình **`v2b ↔ v2c`** giữ nguyên bộ đệm lịch sử `deque(maxlen=12)` |
| **`L`** / **`M`** | Bật/tắt điểm mốc MediaPipe (`L`) · Tắt/bật âm thanh cảnh báo (`M`) |
| **`R`** / **`Q`** | Reset cửa sổ `10s`, lịch sử `deque` và EMA (`R`) · Thoát (`Q` / `ESC`) |

---

## 7. Cấu trúc Thư mục & Kiểm thử Tự động

```text
ML_Study/
├── README.md                              # Tài liệu tổng quan, kỹ thuật & hướng dẫn demo
├── requirements.txt                       # Thư viện Python cho Backend, Frontend, App & Notebooks
├── .streamlit/config.toml                 # Theme tối giản (#2563EB) & cấu hình Streamlit
├── src/
│   ├── core/
│   │   └── feature_extractor.py           # Lõi trích xuất 20 đặc trưng Schema v2.0.0 (Zero Skew)
│   ├── api/                               # [PROJECT 1] FastAPI Backend REST API
│   │   ├── main.py                        # Lifespan nạp v2b/v2c & các HTTP endpoints
│   │   ├── schemas.py                     # Hợp đồng Pydantic v2 + nhãn tiếng Việt & ví dụ Swagger
│   │   ├── model_registry.py              # Suy luận stateless & rút 3 mẫu thực tế UTA-RLDD
│   │   ├── video_pipeline.py              # Pipeline phân tích video + xuất VP80 WebM HUD
│   │   └── live_webcam.py                 # LiveWebcamManager 30 FPS & MJPEG stream
│   ├── frontend/                          # [PROJECT 2] Web UI
│   │   └── streamlit_app.py               # Giao diện FocusGuard 3 Tab + Adaptive Pomodoro
│   └── app/                               # [PROJECT 2 Bổ trợ] Lõi ứng dụng thời gian thực
│       ├── model_loader.py                # Nạp v2b/v2c, Pure-NumPy 1D-CNN, deque cadence 20s
│       ├── pomodoro.py                    # Logic Adaptive Pomodoro & kiểm tra tỷ lệ <= 20%
│       ├── calibrator.py                  # Hiệu chuẩn 3s tách riêng ML (EAR) & Rule (Pose)
│       ├── rule_engine.py                 # Luật R1..R4 (_GraceTimer 0.25s, _distraction_timer)
│       ├── audio_alert.py                 # Còi ADAS 2.0s, nhắc tập trung R4 0.48s, chuông 3.3s
│       ├── hud_renderer.py                # HUD OpenCV 4 vùng & render_clean có pill cảnh báo
│       └── webcam_app.py                  # Desktop Client 30 FPS (Local + --api-url)
├── scripts/
│   ├── run_demo.ps1                       # Khởi chạy FastAPI + Streamlit bằng 1 lệnh
│   ├── verify_api_and_ui.py               # Kiểm thử tích hợp 8 hạng mục Project 1 + Project 2
│   ├── verify_phase5_app.py               # Kiểm thử hồi quy 6 hạng mục Desktop App & R1..R4
│   ├── test_extractor_local.py            # Kiểm thử toán học Schema v2
│   └── prepare_clean_dataset.py           # Hợp nhất & làm sạch mù nhãn dữ liệu UTA-RLDD
├── notebooks/                             # [PROJECT 3] Jupyter Notebooks huấn luyện mô hình
│   ├── 01_feature_extraction/             # Sanity check & trích xuất toàn tập UTA-RLDD
│   ├── 02a_local_eda_and_cleaning.ipynb   # Kiểm toán dữ liệu & EDA
│   ├── 02_cloud_model_training.ipynb      # Step 04: Baseline 10s đơn lẻ
│   ├── 02b_causal_temporal_training.ipynb # Step 04b: Causal Multi-Window + CatBoost (v2b)
│   └── 02c_heterogeneous_ensemble.ipynb   # Step 04c: Heterogeneous Blend + Pure-NumPy CNN (v2c)
├── data/
│   ├── dataset_features_cleaned.csv       # 5,337 cửa sổ sạch sau Gatekeeper
│   ├── dataset_audit_report.json          # Báo cáo kiểm toán toàn vẹn & Subject-Disjoint
│   └── eda_figures/                       # 7 biểu đồ EDA & kiểm toán dữ liệu
└── models/
    ├── face_landmarker.task               # Asset MediaPipe FaceLandmarker (offline)
    ├── models_v2/                         # Artifacts + 6 biểu đồ Step 04
    ├── models_v2b/                        # Production Default + 6 biểu đồ Step 04b
    └── models_v2c/                        # Heterogeneous Option + 5 biểu đồ Step 04c
```

### Chạy bộ kiểm thử tự động
```powershell
# 1. Kiểm thử toàn diện FastAPI + Streamlit (0% emoji, AppTest) + Live Webcam MJPEG + --api-url
python scripts/verify_api_and_ui.py

# 2. Kiểm thử hồi quy 6 hạng mục Desktop App, parity số học, R1..R4 & âm thanh
python scripts/verify_phase5_app.py

# 3. Kiểm thử lõi trích xuất đặc trưng Schema v2
python scripts/test_extractor_local.py --mode synthetic
```
