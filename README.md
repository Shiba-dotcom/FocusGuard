# FocusGuard V2 — Hệ thống Giám sát Tập trung & Cảnh báo Buồn ngủ Thời gian thực

**FocusGuard V2** là hệ thống thị giác máy tính + học máy phát hiện sớm trạng thái mệt mỏi và buồn ngủ khi học tập/làm việc trước webcam, được xây dựng theo triết lý **Clean-Slate Zero-Leakage** trên **100% tập dữ liệu UTA-RLDD** (`60` người tham gia, `180` video gốc, `3` mức sinh lý theo thang KSS: `0 - Focused/Alert`, `1 - Low Vigilant`, `2 - Drowsy`).

---

## 1. Kiến trúc Kỹ thuật Cốt lõi

- **Trích xuất Đặc trưng Schema v2 (`Zero Train–Serve Skew`):** Dùng chung một module thuần NumPy [`src/core/feature_extractor.py`](src/core/feature_extractor.py) từ lúc trích xuất dữ liệu (Colab) đến suy luận webcam thực tế (Local):
  - `20` đặc trưng hành vi bất biến góc đặt camera (loại bỏ góc đầu tĩnh `pitch_mean/yaw_mean/roll_mean` khỏi ML để triệt tiêu *Session Leakage*).
  - Hiệu chuẩn nhân tỷ lệ cho mắt về hằng số sinh lý cố định `REF_EAR = 0.280` từ các frame mở mắt (`eye_blink_score < 0.30`).
  - Chuẩn hóa theo thời gian thực (`FPS-agnostic`, cửa sổ `10.0s`), tách bạch chớp mắt nhanh (`blink_rate`) vs nhắm mắt kéo dài (`avg_closure_duration_sec`), ngưỡng ngáp viền môi trong `mar_yawn_threshold = 0.25`.
- **Mô hình hóa Chuỗi Thời gian Nhân quả (`CT-08-Long`):** Khai thác bộ đệm trượt hữu hạn `deque(maxlen=12)` theo đúng chu kỳ lấy mẫu lúc huấn luyện (`sample_cadence_sec = 20.0s`, tương đương `1–4 phút` gần nhất, `min_periods=1`, `std_ddof=0`, tuyệt đối **không** dùng `expanding` tích lũy từ đầu phiên).
- **Dual Model Engine sạch PyTorch ở máy người dùng:**
  - Mặc định **[`models/models_v2b`](models/models_v2b)** (`CatBoost_multiclass_ct`): `5-Fold Soft-Voting` với EMA `alpha = 0.55` trên vector xác suất `[P0, P1, P2]`, kích thước `693 KB`, độ trễ CPU ~`2.5–4.4 ms`.
  - Tùy chọn chuyển nóng **[`models/models_v2c`](models/models_v2c)** (`Heterogeneous_CatBoost_LGBM_CNN1D_ct`): kết hợp `71% CatBoost + 3% LightGBM + 26% Causal 1D-CNN` (gập BatchNorm chạy bằng **NumPy thuần**, `0` PyTorch), EMA `alpha = 0.45` trên điểm rủi ro liên tục $S \in [0, 2]$, cắt ngưỡng `[0.725, 1.265]`, độ trễ CPU ~`9.7–13.6 ms`.
- **Hybrid Engine (`ML + Geometric Rule Engine`) trên Desktop App ([`src/app/`](src/app/)):** Kết hợp dự đoán ML mỗi `0.5s` với tầng luật hình học chạy trên từng frame (`R1` nhắm mắt `> 1.5s`, `R2` gục đầu `pitch_cal < -20° > 1.5s`, `R3` ngáp `MAR > 0.25 > 1.0s`, `R4` quay mặt/mất mặt `> 2.0s`), kèm âm thanh cảnh báo bất đồng bộ (`winsound` + `cooldown = 5.0s`).

---

## 2. Kết quả Thực nghiệm (Nested `5×4` Official Subject-Disjoint CV)

Tất cả mô hình đều được chấm mù trên `5 Official Subject-Disjoint Folds` (`60` người độc lập, `5,337` cửa sổ, `178` phiên clip):

| Thế hệ Model | `10s` Win Acc | Causal EMA Acc | EMA Composite (`0.5·F1 + 0.5·QWK`) | EMA Severe Err (`0↔2`) | Session Clip Acc (`N=178`) | Clip `0 vs 2` ROC-AUC | Độ trễ CPU `p50` (Colab) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 04:** `LightGBM_ordinal` (`10s` đơn lẻ) | `48.68%` | `51.70%` | `0.4818` | — | `51.12%` | `0.8652` | `5.06 ms` |
| **Step 04b:** `CatBoost_multiclass` (`CT-08-Long`) | `52.45%` | `52.45%` *(52.69% ở `α=0.55`)* | `0.4938` *(0.4962 ở `α=0.55`)* | `8.00%` | **`57.30%`** | **`0.8793`** | **`1.45 ms`** |
| **Step 04c:** `Heterogeneous Ensemble` (`CT-08-Long`) | **`52.52%`** | `52.54%` *(52.65% ở `α=0.45`)* | `0.4937` *(0.4962 ở `α=0.45`)* | **`7.01%`** *(6.85% Warm)* | `55.06%` | `0.8753` | `9.31 ms` |

---

## 3. Cấu trúc Thư mục Dự án

```text
ML_Study/
├── Master-PLAN.md                         # Kế hoạch tổng thể V2 Clean-Slate
├── README.md                              # Tài liệu hướng dẫn & tổng hợp kết quả
├── requirements.txt                       # Thư viện Python cho Local App & Notebooks
├── src/
│   ├── core/
│   │   └── feature_extractor.py           # Lõi trích xuất 20 đặc trưng Schema v2.0.0
│   └── app/
│       ├── model_loader.py                # Nạp v2b/v2c, Pure-NumPy 1D-CNN, deque 20s cadence
│       ├── calibrator.py                  # Hiệu chuẩn 3s phím 'C' (EAR -> ML, Pose -> Rule)
│       ├── rule_engine.py                 # Luật R1..R4 & hợp nhất HybridDecision
│       ├── audio_alert.py                 # Cảnh báo âm thanh bất đồng bộ (cooldown 5s)
│       ├── hud_renderer.py                # Giao diện HUD OpenCV 4 vùng sắc nét
│       └── webcam_app.py                  # Ứng dụng chính & CLI (--source, --headless...)
├── scripts/
│   ├── prepare_clean_dataset.py           # Hợp nhất 10 parts & Gatekeeper mù nhãn
│   ├── test_extractor_local.py            # Kiểm thử toán học Schema v2
│   └── verify_phase5_app.py               # Kiểm thử tự động 6 hạng mục Phase 5
├── notebooks/
│   ├── 01_feature_extraction/             # Sanity check & trích xuất 10 parts UTA-RLDD
│   ├── 02a_local_eda_and_cleaning.ipynb   # Kiểm toán dữ liệu & EDA
│   ├── 02_cloud_model_training.ipynb      # Step 04: 10s Single-Window
│   ├── 02b_causal_temporal_training.ipynb # Step 04b: Causal Multi-Window + CatBoost Winner
│   └── 02c_heterogeneous_ensemble.ipynb   # Step 04c: Heterogeneous Blend + Pure-NumPy CNN
├── data/
│   ├── dataset_features_cleaned.csv       # 5,337 cửa sổ sạch sau Gatekeeper
│   ├── dataset_audit_report.json          # Báo cáo kiểm toán dữ liệu
│   ├── eda_figures/                       # 7 biểu đồ EDA
│   └── raw_batches/                       # Dữ liệu thô trích xuất 10 parts UTA-RLDD
└── models/
    ├── face_landmarker.task               # Asset MediaPipe FaceLandmarker (offline)
    ├── models_v2/                         # Artifacts + 6 biểu đồ Step 04
    ├── models_v2b/                        # Production Default + 6 biểu đồ Step 04b
    └── models_v2c/                        # Heterogeneous Option + 5 biểu đồ Step 04c
```

---

## 4. Cài đặt & Chạy Kiểm thử

```powershell
# 1. Cài đặt các thư viện cần thiết (Python >= 3.11, khuyến nghị 3.12 / 3.13)
pip install -r requirements.txt

# 2. Kiểm thử lõi trích xuất đặc trưng Schema v2 (không cần webcam)
python scripts/test_extractor_local.py --mode synthetic

# 3. Kiểm thử đầu-cuối 6 hạng mục Phase 5 Desktop App (offline, không cần webcam)
python scripts/verify_phase5_app.py
```

---

## 5. Hướng dẫn Chạy Ứng dụng Webcam Thời gian thực

### Các lệnh khởi chạy phổ biến
```powershell
# Chạy mặc định với models_v2b (siêu nhẹ, tự dùng CAP_DSHOW & lật gương trên Windows)
python -m src.app.webcam_app

# Chạy trực tiếp với tổ hợp đa mô hình models_v2c (có ngưỡng S = 0.725 / 1.265)
python -m src.app.webcam_app --model-dir models/models_v2c

# Tinh chỉnh ngưỡng khi demo thuyết trình (nới ngưỡng ngáp tránh nói chuyện chạm ngưỡng)
python -m src.app.webcam_app --yawn-mar 0.32 --yawn-sec 1.2 --cooldown-sec 5.0

# Chạy trên một file video có sẵn (hỗ trợ xuất báo cáo JSON / video HUD)
python -m src.app.webcam_app --source path/to/video.mp4 --export-json report.json
```

### Bảng Phím tắt Tương tác trong Cửa sổ Demo
| Phím | Chức năng |
| :---: | :--- |
| **`C`** | **Hiệu chuẩn cá nhân (`3.0s`)**: ngồi thẳng, mở mắt bình thường để chuẩn hóa `ear_base` (ML) & tư thế chuẩn (Rule) |
| **`V`** | **Chuyển nóng Model (`v2b ↔ v2c`)** ngay khi đang chạy mà vẫn giữ nguyên lịch sử `deque(maxlen=12)` |
| **`L`** | Bật / Tắt hiển thị điểm mốc mắt, đồng tử và môi của MediaPipe |
| **`M`** | Tắt / Bật âm thanh cảnh báo tức thì |
| **`R`** | Reset bộ đệm `10s`, lịch sử `deque(maxlen=12)` và bộ lọc EMA về trạng thái ban đầu |
| **`Q` / `ESC`** | Thoát ứng dụng gọn gàng |
