# MASTER PLAN V2: HỆ THỐNG ĐÁNH GIÁ MỨC ĐỘ TẬP TRUNG & TỈNH TÁO HỌC TẬP QUA WEBCAM (100% UTA-RLDD, SCHEMA V2)

> **Trạng thái:** Bản kế hoạch chính thức V2 (Clean-Slate Single-Domain Architecture — bản V1 hỗn hợp DAiSEE+UTA-RLDD đã được lưu trữ tại git tag `v1-archive`).  
> **Phạm vi dữ liệu:** 100% **UTA-RLDD** — toàn bộ 10 gói `Fold1_part1.zip` .. `Fold5_part2.zip` (`60` người tham gia × `3` trạng thái = `180` video).  
> **Cấu hình đã chốt:** `WINDOW_SIZE_SEC = 10.0s`, `30` cửa sổ không chồng lấn/video (`5,400` dòng cân bằng `1:1:1`), `20` đặc trưng ML bất biến phiên quay (`Schema v2` = `33` cột), hiệu chuẩn nhân tỷ lệ cho EAR (`REF_EAR = 0.280`), ngưỡng ngáp `mar_yawn_threshold = 0.25`, ngưỡng chất lượng thống nhất `valid_frame_ratio >= 0.50`.

---

## 1. KIẾN TRÚC TỔNG THỂ & TRIẾT LÝ SẠCH TỪ ĐẦU (CLEAN-SLATE ARCHITECTURE)

1. **Chuyển đổi 100% sang bộ dữ liệu UTA-RLDD (toàn bộ 10 parts):**
   - Khai thác toàn bộ 10 gói `.zip` từ `Fold1_part1.zip` đến `Fold5_part2.zip` (`60` người tham gia `rldd_01` .. `rldd_60`, mỗi người có đủ 3 video dài tương ứng 3 mức tỉnh táo trên thang KSS: `0 - Alert`, `5 - Low Vigilant`, `10 - Drowsy` $\rightarrow$ tổng `180` video).
   - Loại bỏ hoàn toàn tập DAiSEE khỏi pipeline huấn luyện, triệt tiêu 100% lỗi **Domain Confounding**.
2. **Loại bỏ triệt để 3 nguồn rò rỉ dữ liệu (Target Leakage & Session Leakage):**
   - **Leakage 1 (Khâu lấy mẫu video):** Xóa hoàn toàn hàm `_score_window_purity` trong `video_worker.py` (không dùng nhãn thật để chấm điểm chọn cửa sổ).
   - **Leakage 2 (Khâu tiền xử lý local):** Xóa hoàn toàn hàm lọc cứng theo nhãn `apply_gatekeeper_and_denoising` trước khi chia Train/Test.
   - **Leakage 3 (Hiệu chuẩn góc đầu xuyên phiên quay — Session Leakage):**
     - Trong UTA-RLDD, mỗi người quay 3 video `0`, `5`, `10` ở **3 thời điểm/buổi khác nhau**, góc đặt điện thoại và tư thế ngồi lệch nhau giữa các video.
     - **Quy tắc bất biến phiên quay:** Chỉ hiệu chuẩn xuyên video cho đặc trưng giải phẫu cố định (`EAR`), và **loại bỏ hoàn toàn góc đầu tĩnh (`pitch_mean`, `yaw_mean`, `roll_mean`) khỏi đầu vào của mô hình ML**. Mô hình ML chỉ nhận các đặc trưng động lực học nội tại của cửa sổ (`pitch_std`, `yaw_std`, `roll_std`, `pitch_drop_max`) vốn bất biến 100% với vị trí đặt camera.

### Cây thư mục mục tiêu (`FocusGuard / ML_Study`)

```text
ML_Study/
├── PLAN.md                                  # Bản thiết kế kiến trúc & lộ trình V2 duy nhất
├── README.md                                # Hướng dẫn cài đặt, chạy Cloud Notebooks và Local App
├── requirements.txt                         # Dependencies cho môi trường Local Inference & Dev
├── .gitignore                               # Chặn .venv/, .env, token, media, file tạm
│
├── src/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   └── feature_extractor.py             # [SINGLE-FILE CORE - SCHEMA V2] 20 đặc trưng ML + 12 metadata/ablation
│   └── app/
│       ├── __init__.py
│       ├── webcam_app.py                    # Luồng chính Real-time Inference (10s deque, bước 0.5s), Gatekeeper, EMA
│       ├── calibrator.py                    # Hiệu chuẩn 3s đầu (Phím 'C'): EAR nhân tỷ lệ cho ML + Pose cho Rule
│       ├── hud_renderer.py                  # Giao diện HUD OpenCV
│       └── audio_alert.py                   # Cảnh báo âm thanh bất đồng bộ khi Drowsy_Disengaged kéo dài
│
├── notebooks/
│   ├── 01_feature_extraction/               # Kiểm chứng ngưỡng ngáp + trích xuất 10 parts UTA-RLDD -> raw_batches
│   ├── 02a_local_eda_and_cleaning.ipynb     # Kiểm toán phân bố, Single-Feature ROC-AUC nội bộ UTA-RLDD
│   └── 02_cloud_model_training.ipynb        # 5-Fold Subject CV, Ablation Study (Raw vs Calibrated EAR), Optuna, Export
│
├── scripts/
│   ├── test_extractor_local.py              # Unit test toàn diện Schema v2 (Synthetic / Video / Webcam)
│   └── prepare_clean_dataset.py             # Hợp nhất batch 10 parts, Gatekeeper mù nhãn (>=0.50), kiểm toán CSV
│
├── data/
│   ├── raw_batches/                         # Các file CSV trích xuất từ 10 parts UTA-RLDD
│   └── dataset_features_cleaned.csv         # Bảng đặc trưng hợp nhất sạch sau Gatekeeper (>=0.50)
│
└── models/
    ├── face_landmarker.task                 # MediaPipe Face Landmarker model (478 landmarks + 52 blendshapes)
    ├── best_model.pkl                       # Mô hình tốt nhất từ Cloud
    ├── scaler.pkl                           # Bộ chuẩn hóa đặc trưng
    ├── feature_metadata.json                # Schema v2 contract, REF_EAR=0.280, thresholds, versions
    └── requirements_inference.txt           # Phiên bản thư viện môi trường huấn luyện
```

---

## 2. GIẢI TRÌNH HỌC THUẬT & ÁNH XẠ NGỮ NGHĨA 3 LỚP + TẦNG HÌNH HỌC

### 2.1. Bối cảnh thu thập thực tế của UTA-RLDD (Ghoddoosian et al., CVPRW 2019)
- Toàn bộ `180` video của UTA-RLDD được `60` người tham gia tự quay khuôn mặt trong nhà (indoor) bằng điện thoại hoặc webcam đặt cố định ở khoảng cách `30–70 cm` khi ngồi nhìn thiết bị/màn hình theo 3 mức sinh lý chuẩn **Karolinska Sleepiness Scale (KSS)**: `0 - Alert` (KSS 1–3), `5 - Low Vigilant` (KSS 6–7), `10 - Drowsy` (KSS 8–9).
- Các tín hiệu sinh trắc học khuôn mặt (`EAR`, `PERCLOS`, nhịp/thời lượng nhắm mắt, ngáp, gục đầu, biểu cảm cơ mặt) tương đồng trực tiếp với bối cảnh sinh viên ngồi học trực tuyến trước webcam.

### 2.2. Ánh xạ 3 lớp ML + 1 trạng thái Hình học trên Desktop App

| Nhãn gốc UTA-RLDD | Nhãn mục tiêu trong Model (`label`) | Ngữ nghĩa trong Hệ thống Giám sát Học tập | Cơ chế xử lý trên Desktop App |
|---|---|---|---|
| `0` / `Alert` | **`0 - Focused / Alert`** | Tỉnh táo cao độ, mắt mở ổn định, chú ý | Trạng thái tích cực (Xanh lá), tích lũy Focus Score |
| `5` / `Low Vigilant` | **`1 - Low_Vigilant / Early_Fatigue`** | Suy giảm chú ý, mệt mỏi sớm / chớm lơ đãng | **Cảnh báo sớm (Vàng cam):** nhắc nghỉ giải lao / lấy lại nhịp tập trung |
| `10` / `Drowsy` | **`2 - Drowsy / Disengaged`** | Buồn ngủ nặng, nhắm mắt kéo dài, ngáp, gục đầu | **Cảnh báo khẩn cấp (Đỏ + Âm thanh):** kích hoạt cảnh báo nếu kéo dài $\ge 3.0\text{s}$ |
| *(Tầng App – Cùng phiên ngồi)* | **`Face_Lost / Looking_Away`** | Quay đầu/cúi ngửa lệch khỏi màn hình (`\|yaw_cal\| > 25°`, `\|pitch_cal\| > 20°`) hoặc rời bàn (`valid_frame_ratio < 0.50`) | Dùng góc đầu hiệu chuẩn theo phím `C` **trong cùng 1 phiên ngồi thực tế** — tách biệt hoàn toàn với mô hình ML |

---

## 3. ĐẶC TẢ TOÁN HỌC & SÁU GIẢI PHÁP KỸ THUẬT (SCHEMA V2)

### 3.1. Hiệu chuẩn Nhân Tỷ lệ cho EAR (`apply_ear_calibration`) & Lọc Nháy mắt Baseline
1. **Lọc frame không nháy mắt khi tính `ear_base`:**
   - Từ đoạn `[5.0s, 35.0s]` của video `0 - Alert` (khi trích xuất dataset) hoặc `3.0s` đầu khi nhấn phím `C` (trên Webcam App), lọc các frame hợp lệ đang **không nhắm/chớp mắt**:
     $$\text{open\_frames} = \{f \mid f.\text{valid} = \text{True} \;\land\; f.\text{eye\_blink\_score} < 0.30\}$$
   - Chỉ sử dụng `open_frames` khi đủ số lượng tối thiểu $\text{min\_open} = \max(5,\; \lfloor 0.15 \times |\text{valid\_frames}| \rfloor)$ và tính $\text{ear\_base} = \text{median}(\{f.\text{ear\_raw} \mid f \in \text{open\_frames}\})$.
   - Ngược lại (`len(open_frames) < min_open`, ví dụ người mắt nhỏ bẩm sinh có nền `eyeBlink` quanh `0.30–0.35`), **fallback lấy trung vị của nửa trên (top 50%) giá trị `ear_raw`** trong `valid_frames` để chống lệch do vài frame nhiễu lọt lọc.
   - Trên video `0 - Alert`, các cửa sổ Train/Eval chỉ lấy mẫu từ sau giây `35.0` để tránh trùng với đoạn baseline `[5.0s, 35.0s]`.
2. **Phép nhân tỷ lệ về hằng số sinh lý cố định `REF_EAR = 0.280`:**
   - Không dùng phép cộng/trừ tuyến tính (vì biên độ dao động mắt nhỏ khác biên độ mắt to) và không dùng thống kê tập Train khi trích xuất (tránh rò rỉ giữa các fold):
     $$\text{scale} = \frac{0.280}{\text{clip}(\text{ear\_base},\; 0.12,\; 0.45)}$$
     $$\text{EAR}_{\text{cal}, i} = \text{EAR}_{\text{raw}, i} \times \text{scale}$$
   - Sau khi quy đổi $\text{EAR}_{\text{cal}, i}$, áp dụng cùng công thức này cho cả 3 video `0`, `5`, `10` của mỗi người khi trích xuất và cho từng frame trên Webcam App (**Zero Train–Serve Skew**).
3. **Lưu song song cột thô để phục vụ Ablation Study:**
   - Lưu đồng thời `ear_base`, `ear_mean_raw`, `perclos_raw` (tính từ $\text{EAR}_{\text{raw}} < 0.21$) và `pitch_mean_raw`, `yaw_mean_raw`, `roll_mean_raw` trong `METADATA_COLUMNS` để kiểm chứng hiệu quả của Calibration và chứng minh vắng bóng Session Leakage ở Notebook 02.

### 3.2. Quy ước Dấu Góc `pitch` & Công thức `pitch_drop_max`
- Trong `compute_euler_angles_from_matrix(transformation_matrix)` (đảo dấu từ góc xoay quanh trục $+X$ của hệ trục camera OpenGL MediaPipe, đã kiểm chứng trực tiếp trên ảnh cực trị Sanity Check 2.0 `pitch_sign_verification.png`):
  $$\text{pitch} = -\text{atan2}(R_{2,1},\; R_{2,2}) \times \frac{180}{\pi}, \quad \text{chuẩn hóa về } [-90^\circ, +90^\circ]$$
- **Quy ước dấu đã kiểm chứng trên mã nguồn & dữ liệu trích xuất từ MediaPipe FaceLandmarker:**
  - **Cúi / gục đầu xuống** làm góc `pitch` **âm xuống ($\text{pitch} < 0^\circ$)**.
  - **Ngửa đầu lên** làm góc `pitch` **dương lên ($\text{pitch} > 0^\circ$)**.
- **Công thức biên độ gục đầu nội tại cửa sổ (`pitch_drop_max`):**
  $$\text{pitch\_drop\_max} = \max\Big(0.0,\; \text{median}(\text{pitch}_{\text{win}}) - P_5(\text{pitch}_{\text{win}})\Big)$$
  Dùng phân vị 5% ($P_5$, tương đương `0.5s` trong cửa sổ `10s`) thay cho `min` để vừa bắt trọn cú gục đầu thật ($\ge 0.5\text{s}$), vừa chống nhiễu nhảy tọa độ tức thời 1–3 frame của MediaPipe và **bất biến 100% với góc đặt camera** của từng buổi quay.

### 3.3. Tách biệt `blink_rate` và `avg_closure_duration_sec`
- Giữ nguyên máy trạng thái có trễ (Hysteresis: đóng khi `EAR < 0.21` hoặc `eye_blink_score > 0.55`; mở lại khi `EAR >= 0.23` và `eye_blink_score <= 0.45`):
  - **`blink_rate` (chớp mắt nhanh):** Chỉ đếm các sự kiện đóng–mở hoàn chỉnh có thời lượng nằm trong **`[0.05s, 0.40s]`**, chuẩn hóa về thang `window_size_sec = 10.0s`:
    $$\text{blink\_rate} = N_{\text{blinks}} \times \frac{10.0}{T_{\text{valid}} + \epsilon}$$
  - **`avg_closure_duration_sec` (thời lượng nhắm mắt trung bình — thay cho `avg_blink_duration_sec`):** Ghi nhận mọi sự kiện nhắm mắt có thời lượng $\ge 0.05\text{s}$ (bao gồm cả cơn nhắm kéo dài `> 0.40s` và trường hợp mắt vẫn đang nhắm tới cuối cửa sổ), chặn trần tại **`3.00s`** (`min(duration, 3.00)`):
    $$\text{avg\_closure\_duration\_sec} = \frac{1}{|C|} \sum_{d \in C} \min(d,\; 3.00) \quad (\text{với } d \ge 0.05\text{s},\; \text{trả về } 0.0 \text{ nếu } C = \emptyset)$$
    Nhờ nới trần lên `[0.05s, 3.00s]`, các cửa sổ `Drowsy` nhắm mắt kéo dài `> 0.40s` sẽ cho giá trị lớn rõ rệt (`0.5s – 3.0s`) thay vì bị rớt về `0.0`.

### 3.4. Hiệu chỉnh Thang đo `MAR` (`mar_yawn_threshold = 0.25`) & Mở rộng Nhóm Miệng
- Với công thức `compute_mar` dùng 8 điểm viền môi trong (Inner Lip), kiểm toán thực tế và Sanity Check 2.0 trên `Fold1_part1` (`270` cửa sổ) cho thấy không ngáp `mar_max <= 0.1513` (`0.00%` báo giả ở `>= 0.20`), trong khi ngáp thật ở Lớp 2 đạt `mar_max = 0.5057 (p99) – 0.9498 (max)`.
- Hạ ngưỡng ngáp từ `0.60` và chốt cứng **`mar_yawn_threshold = 0.25`** (sau Sanity Check 2.0 trên `Fold1_part1`) để vừa tạo biên an toàn chống nhiễu nói chuyện/cười vừa bắt trọn ngáp thật.
- Bổ sung `mar_p90` (phân vị 90% MAR trong cửa sổ `10s`) để bắt trọn trạng thái hé/mở miệng kéo dài khi ngáp.

### 3.5. Cấu hình Cửa sổ `10.0s`, Lấy mẫu Mù nhãn & Tự động Xoay Video Điện thoại
- **Độ dài cửa sổ:** `WINDOW_SIZE_SEC = 10.0s` (trên Webcam App vẫn suy luận trượt mỗi `0.5s` trên bộ đệm `deque` `10.0s`).
- **Lấy mẫu độc lập nhãn:** Bỏ đoạn đầu (`[0, 35s]` cho video `0`; `[0, 5s]` cho video `5` và `10`) và `5s` cuối; rải đều **`30` cửa sổ `10.0s` không chồng lấn** trên mỗi video bằng `np.linspace` (`60 người × 3 video × 30 = 5,400 dòng`, `1,800` dòng/lớp).
- **Ngưỡng chất lượng thống nhất:** Áp một ngưỡng mù nhãn duy nhất **`valid_frame_ratio >= 0.50`** xuyên suốt từ trích xuất đến Gatekeeper (không nâng lên `0.70` để tránh bỏ sót các đoạn gục đầu sâu/che tay ngáp).
- **Tự động dò góc xoay (`_detect_best_rotation`):** Kiểm tra 8–10 frame rải đều của mỗi video UTA-RLDD ở 4 góc OpenCV (`None`, `ROTATE_90_CLOCKWISE`, `ROTATE_180`, `ROTATE_90_COUNTERCLOCKWISE`); ưu tiên `None` nếu đạt tỉ lệ phát hiện mặt $\ge 80\%$, ngược lại khóa góc có tỉ lệ phát hiện cao nhất.
- **Chuẩn hóa FPS thực tế:** Giữ nguyên `CAP_PROP_POS_MSEC` + `_compute_time_weights` (`MAX_FRAME_DT_SEC = 0.25s`).

### 3.6. Hợp đồng Dữ liệu Schema v2 (`33` Cột Cố định)

1. **`METADATA_COLUMNS` (12 cột — không đưa vào model ML):**
   - Định danh & chất lượng (6): `clip_id`, `subject_id`, `fold_id`, `source_dataset`, `window_index`, `valid_frame_ratio`
   - Đối chứng Ablation & Kiểm toán Session (6): `ear_base`, `ear_mean_raw`, `perclos_raw`, `pitch_mean_raw`, `yaw_mean_raw`, `roll_mean_raw`
2. **`FEATURE_COLUMNS` (20 đặc trưng ML bất biến phiên quay):**
   - **Mắt & Chớp/Nhắm mắt (8):** `ear_mean`, `ear_std`, `ear_min`, `ear_p10`, `perclos`, `blink_rate`, `avg_closure_duration_sec`, `eye_blink_mean`
   - **Miệng & Ngáp (4):** `mar_mean`, `mar_max`, `mar_p90`, `yawn_ratio`
   - **Động lực học Đầu & Ánh nhìn (5):** `pitch_std`, `yaw_std`, `roll_std`, `pitch_drop_max`, `gaze_off_center_ratio`
   - **Biểu cảm Cơ mặt Blendshapes (3):** `brow_down_mean`, `brow_inner_up_mean`, `mouth_frown_mean`
3. **Target (1 cột):** `label` $\in \{0, 1, 2\}$ (`0 = Focused/Alert`, `1 = Low_Vigilant/Early_Fatigue`, `2 = Drowsy/Disengaged`).

---

## 4. LỘ TRÌNH TRIỂN KHAI 5 BƯỚC (V2)

1. **Bước 1 — Core Module & Unit Tests (`src/core/feature_extractor.py`, `src/core/__init__.py`, `scripts/test_extractor_local.py`):**
   - Cài đặt đầy đủ Schema v2 (33 cột), hàm `apply_ear_calibration` nhân tỷ lệ với `REF_EAR = 0.280`, `UserBaseline.from_frames` lọc `eye_blink_score < 0.30` (fallback top-50% `ear_raw` nếu ít `open_frames`), `pitch_drop_max = max(0, median - P_5)`, `avg_closure_duration_sec` trong `[0.05s, 3.00s]`, `mar_yawn_threshold = 0.25`, `map_target_label` cho 3 lớp UTA-RLDD.
   - Chạy kiểm thử synthetic pass 100% tại local.
2. **Bước 2 — Kiểm chứng Ngưỡng Ngáp & Trích xuất 10 Parts UTA-RLDD (`notebooks/01_feature_extraction/`):**
   - **2.0:** Sanity check khảo sát ngưỡng `mar_yawn_threshold` (`0.15 -> 0.35`) và kiểm chứng dấu `pitch` trên 3 subject đầu từ `Fold1_part1` (đã hoàn tất và chốt `mar_yawn_threshold = 0.25`, `pitch_deg = -pitch_deg`).
   - **2.1:** Trích xuất cuốn chiếu toàn bộ 10 parts (`Fold1_part1` .. `Fold5_part2`, hỗ trợ nạp từ Private Kaggle Dataset hoặc Google Drive API/OAuth Token), xử lý xoay video tự động, quy trình 2 pha theo từng `subject_id` (tính `ear_base` từ `[5s, 35s]` của video `0`, rồi lấy mẫu đều `30` cửa sổ `10s` không dùng `_score_window_purity` trên cả 3 video `0`, `5`, `10`).
3. **Bước 3 — Tổng hợp & Kiểm toán Local (`scripts/prepare_clean_dataset.py`, `notebooks/02a_local_eda_and_cleaning.ipynb`):**
   - Hợp nhất các batch 10 parts (~5,400 dòng, 60 subjects, 5 folds), chỉ áp Gatekeeper mù nhãn `valid_frame_ratio >= 0.50`, kiểm toán Single-Feature ROC-AUC nội bộ cho cả 3 cặp `0 vs 2`, `0 vs 1`, `1 vs 2`.
4. **Bước 4 — Huấn luyện, Ablation Study & Đóng gói (`notebooks/02_cloud_model_training.ipynb`):**
   - Đánh giá chuẩn theo **Official 5-Fold Subject-Independent CV** (`fold_id` `1..5`, 12 người/fold).
   - Ablation Study so sánh **Raw EAR vs Calibrated EAR (`REF_EAR = 0.280`)**.
   - Benchmark Random Forest, XGBoost, LightGBM, CatBoost, Logistic Regression/MLP và **Ordinal 2-Stage Classifier** (`P(y >= 1)`, `P(y == 2)`), tối ưu Optuna (`Macro-F1`) + tinh chỉnh ngưỡng xác suất Out-of-Fold cho Lớp `1` + giảm trọng số mẫu nhiễu bên trong Train Fold Only.
   - Xuất `best_model.pkl`, `scaler.pkl`, `feature_metadata.json`, `requirements_inference.txt`.
5. **Bước 5 — Desktop Webcam App (`src/app/`):**
   - Xây dựng `calibrator.py`, `webcam_app.py`, `hud_renderer.py`, `audio_alert.py` với cửa sổ `10.0s` trượt mỗi `0.5s`, Gatekeeper, tầng Rule hình học cùng phiên ngồi (`Looking_Away`) và EMA Smoothing ($\alpha = 0.35$).
