# MASTER PLAN: HỆ THỐNG ĐÁNH GIÁ MỨC ĐỘ TẬP TRUNG HỌC TẬP QUA WEBCAM THEO THỜI GIAN THỰC

> **Kiến trúc mục tiêu:** Hybrid ML System (Cloud Feature Extraction & Model Training trên Kaggle/Colab + Real-time Local Inference trên máy cá nhân)  
> **Nguyên tắc cốt lõi:** Zero Train-Serve Skew, FPS-Agnostic Temporal Feature Engineering, Subject-Independent Validation, Frame-level Baseline Calibration.

---

## 1. KIẾN TRÚC TỔNG THỂ & CẤU TRÚC THƯ MỤC (DIRECTORY TREE)

Hệ thống được chia thành 3 phân hệ độc lập nhưng liên kết chặt chẽ qua **Shared Core Module** (`src/core/feature_extractor.py`) và **Interface Contract** (`feature_metadata.json`, `dataset_features.csv`):

```text
ML_Study/
├── PLAN.md                                  # Bản thiết kế kiến trúc & lộ trình triển khai tổng thể
├── README.md                                # Hướng dẫn cài đặt, chạy Cloud Notebooks và Local App
├── requirements.txt                         # Dependencies cho môi trường Local Inference & Dev
│
├── src/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   └── feature_extractor.py             # [SINGLE-FILE CORE] Tính toán 18 đặc trưng (0 phụ thuộc nội bộ,
│   │                                        # nhúng trực tiếp lên Kaggle qua %%writefile / Utility Script)
│   └── app/
│       ├── __init__.py
│       ├── webcam_app.py                    # Luồng chính Real-time Inference, Gatekeeper, EMA Smoothing
│       ├── calibrator.py                    # Module hiệu chuẩn 3 giây đầu (Phím 'C') & Frame-level Alignment
│       ├── hud_renderer.py                  # Giao diện HUD OpenCV (Lưới mắt, trục Pose, thanh điểm tập trung)
│       └── audio_alert.py                   # Cảnh báo âm thanh bất đồng bộ khi Drowsy_Disengaged kéo dài
│
├── notebooks/
│   ├── 01_kaggle_feature_extraction.ipynb   # Trích xuất đa tiến trình DAiSEE + UTA-RLDD/NTHU-DDD -> CSV
│   └── 02_cloud_model_training.ipynb        # EDA, StratifiedGroupKFold, Optuna (RF/XGB/LGBM), SHAP, Export
│
├── scripts/
│   └── test_extractor_local.py              # Script kiểm thử nhanh feature_extractor.py trên 1 video/webcam (Phase 1)
│
├── models/                                  # Chứa tạo phẩm tải từ Cloud & model MediaPipe
│   ├── face_landmarker.task                 # MediaPipe Face Landmarker model (478 landmarks + 52 blendshapes)
│   ├── best_model.pkl                       # Mô hình phân loại tốt nhất từ Cloud
│   ├── scaler.pkl                           # Bộ chuẩn hóa đặc trưng (StandardScaler / RobustScaler)
│   ├── feature_metadata.json                # Hợp đồng giao tiếp Cloud -> Local (Schema, Medians, Versions)
│   └── requirements_inference.txt           # Phiên bản thư viện đóng băng từ môi trường huấn luyện Cloud
│
└── data/
    ├── sample_video.mp4                     # Video mẫu phục vụ kiểm thử nhanh ở Phase 1
    └── dataset_features.csv                 # Bảng đặc trưng hoàn chỉnh xuất từ Kaggle (Phase 2)
```

### Cơ chế đồng bộ Cloud – Local chống Train-Serve Skew
- File `src/core/feature_extractor.py` được thiết kế theo chuẩn **Self-Contained Module**: chỉ import các thư viện chuẩn (`math`, `time`, `collections`, `typing`, `dataclasses`) và 4 thư viện khoa học (`numpy`, `scipy`, `cv2`, `mediapipe`).
- Không import bất kỳ module con nào khác của dự án. Nhờ đó, file này có thể được copy nguyên bản vào cell đầu tiên của `01_kaggle_feature_extraction.ipynb` bằng magic command `%%writefile feature_extractor.py` hoặc gắn làm Kaggle Utility Script.

---

## 2. ĐẶC TẢ TOÁN HỌC & XỬ LÝ NGOẠI LỆ (MATHEMATICAL SPEC & EDGE CASES)

### 2.1. Hệ chỉ số điểm mốc MediaPipe (478 Face Landmarks)

Với mỗi khung hình có kích thước $(W, H)$, tọa độ điểm mốc thứ $k$ được quy đổi về không gian pixel 2D/3D đẳng hướng:
$$P_k = (x_k \cdot W,\; y_k \cdot H,\; z_k \cdot W)$$
Trong các công thức tỉ lệ khoảng cách 2D (EAR, MAR, Iris), sử dụng khoảng cách Euclid 2D $d(P_a, P_b) = \sqrt{(X_a - X_b)^2 + (Y_a - Y_b)^2}$ với hằng số chống chia cho 0 là $\epsilon = 10^{-6}$.

#### A. Eye Aspect Ratio (EAR)
- **Mắt trái (Left Eye - 6 điểm):** `[33, 160, 158, 133, 153, 144]`
  - Khóe mắt ngang: $p_1 = 33$ (ngoài), $p_4 = 133$ (trong)
  - Mí trên: $p_2 = 160,\; p_3 = 158$
  - Mí dưới: $p_5 = 153,\; p_6 = 144$
- **Mắt phải (Right Eye - 6 điểm):** `[362, 385, 387, 263, 373, 380]`
  - Khóe mắt ngang: $p_1 = 362$ (trong), $p_4 = 263$ (ngoài)
  - Mí trên: $p_2 = 385,\; p_3 = 387$
  - Mí dưới: $p_5 = 373,\; p_6 = 380$
- **Công thức tính:**
  $$\text{EAR}_{\text{left}} = \frac{d(P_{160}, P_{144}) + d(P_{158}, P_{153})}{2 \cdot d(P_{33}, P_{133}) + \epsilon}, \quad \text{EAR}_{\text{right}} = \frac{d(P_{385}, P_{380}) + d(P_{387}, P_{373})}{2 \cdot d(P_{362}, P_{263}) + \epsilon}$$
  $$\text{EAR} = \frac{\text{EAR}_{\text{left}} + \text{EAR}_{\text{right}}}{2}$$

#### B. Mouth Aspect Ratio (MAR – Viền môi trong / Inner Lip)
Sử dụng 8 điểm mốc viền môi trong để loại bỏ nhiễu do độ dày môi của từng cá nhân:
- **Khóe miệng trong ngang:** $p_{\text{left}} = 78$, $p_{\text{right}} = 308$
- **3 cặp điểm dọc viền môi trong (trên – dưới):**
  - Cặp trái: $(81, 178)$
  - Cặp giữa: $(13, 14)$
  - Cặp phải: $(311, 402)$
- **Công thức tính:**
  $$\text{MAR} = \frac{d(P_{81}, P_{178}) + d(P_{13}, P_{14}) + d(P_{311}, P_{402})}{3 \cdot d(P_{78}, P_{308}) + \epsilon}$$

#### C. Iris Gaze Ratio (`gaze_off_center_ratio`)
- **Tâm đồng tử (Iris Center):** Mắt trái $P_{\text{iris\_L}} = 468$ (vòng mống mắt: `469, 470, 471, 472`), Mắt phải $P_{\text{iris\_R}} = 473$ (vòng mống mắt: `474, 475, 476, 477`).
- **Điểm mốc tham chiếu hốc mắt:**
  - Mắt trái: Ngang $(P_{33}, P_{133})$, Dọc $(P_{159}, P_{145})$
  - Mắt phải: Ngang $(P_{362}, P_{263})$, Dọc $(P_{386}, P_{374})$
- **Công thức chiếu trục (Vector Projection):**
  Chiếu vị trí đồng tử lên trục ngang hốc mắt $\vec{u} = P_{\text{inner}} - P_{\text{outer}}$ để bất biến với góc nghiêng đầu nhẹ (roll):
  $$r_{x, \text{eye}} = \frac{(P_{\text{iris}} - P_{\text{outer}}) \cdot \vec{u}}{\|\vec{u}\|_2^2 + \epsilon} \in [0, 1]$$
  Tương tự cho trục dọc $r_{y, \text{eye}}$ qua trung điểm mí trên – mí dưới. Lấy trung bình 2 mắt:
  $$\Delta g_x = \left|\frac{r_{x,L} + r_{x,R}}{2} - 0.5\right|, \quad \Delta g_y = \left|\frac{r_{y,L} + r_{y,R}}{2} - 0.5\right|$$
- Một frame được đánh dấu là **lệch ánh nhìn (`is_gaze_off_center = True`)** khi mắt đang mở ($\text{EAR}_{\text{calibrated}} \ge 0.21$) VÀ ($\Delta g_x > 0.15$ HOẶC $\Delta g_y > 0.18$).

---

### 2.2. Chuyển đổi Ma trận xoay 4x4 sang góc Euler (`pitch`, `yaw`, `roll`)

MediaPipe Face Landmarker (khi bật `output_facial_transformation_matrixes=True`) trả về ma trận biến đổi đồng nhất $M \in \mathbb{R}^{4 \times 4}$ từ hệ tọa độ khuôn mặt chuẩn sang hệ tọa độ camera (Right-handed: $+X$ sang phải, $+Y$ hướng lên, $-Z$ hướng từ camera vào mặt).

Ma trận xoay $R_{3 \times 3}$ được lấy từ khối trên bên trái $M[0:3, 0:3]$ và chuẩn hóa cột đơn vị (để loại bỏ hệ số tỉ lệ nếu có):
$$\vec{c}_j = \frac{M[0:3, j]}{\|M[0:3, j]\|_2 + \epsilon} \quad (j \in \{0, 1, 2\}), \quad R = [\vec{c}_0, \vec{c}_1, \vec{c}_2]$$

Trích xuất góc Euler theo quy ước Tait-Bryan (đơn vị: độ - degrees):
$$\text{pitch} = \text{atan2}(R_{2,1},\; R_{2,2}) \times \frac{180}{\pi} \quad \text{(Gập/ngửa đầu: cúi đầu } < 0^\circ \text{ hoặc } > 0^\circ \text{ tùy chiều trục)}$$
$$\text{yaw} = \text{atan2}\left(-R_{2,0},\; \sqrt{R_{2,1}^2 + R_{2,2}^2}\right) \times \frac{180}{\pi} \quad \text{(Quay trái/phải)}$$
$$\text{roll} = \text{atan2}(R_{1,0},\; R_{0,0}) \times \frac{180}{\pi} \quad \text{(Nghiêng đầu chống cằm)}$$

*(Lưu ý: Nếu góc `pitch` có điểm nhảy $\pm 180^\circ$ do hệ trục tọa độ gốc, áp dụng phép dịch chuẩn hóa về miền $[-90^\circ, +90^\circ]$ sao cho tư thế nhìn thẳng tự nhiên có $\text{pitch} \approx 0^\circ, \text{yaw} \approx 0^\circ, \text{roll} \approx 0^\circ$).*

---

### 2.3. Công thức chuẩn hóa theo thời gian thực (FPS-Agnostic Temporal Features)

Giả sử trong một cửa sổ trượt danh định $W = 5.0\text{s}$ có tổng cộng $N_{\text{total}}$ khung hình đọc từ video/webcam tại các mốc thời gian $t_1 < t_2 < \dots < t_{N_{\text{total}}}$ (tính bằng giây), trong đó có $N_{\text{valid}}$ khung hình phát hiện được khuôn mặt thành công:

1. **Tỉ lệ khung hình hợp lệ (`valid_frame_ratio`):**
   $$\text{valid\_frame\_ratio} = \frac{N_{\text{valid}}}{\max(N_{\text{total}}, 1)} \in [0.0, 1.0]$$
2. **Trọng số thời gian của từng frame hợp lệ ($\Delta t_i$):**
   Với danh sách các mốc thời gian của các frame hợp lệ $t^{(v)}_1, t^{(v)}_2, \dots, t^{(v)}_{N_{\text{valid}}}$:
   - Khoảng thời gian đại diện cho frame hợp lệ thứ $i$ ($i \ge 2$):
     $$\Delta t_i = \min\left(t^{(v)}_i - t^{(v)}_{i-1},\; \Delta t_{\max}\right)$$
     với $\Delta t_{\max} = 0.25\text{s}$ để chặn việc một khoảng mất dấu khuôn mặt dài bị cộng dồn sai vào thời gian nhắm mắt/ngáp của frame ngay sau đó.
   - Với frame đầu tiên ($i = 1$): $\Delta t_1 = \text{median}(\{\Delta t_2, \dots, \Delta t_{N_{\text{valid}}}\})$ (hoặc $1/30\text{s}$ nếu chỉ có 1 frame).
   - Tổng thời gian hợp lệ thực tế trong cửa sổ:
     $$T_{\text{valid}} = \sum_{i=1}^{N_{\text{valid}}} \Delta t_i$$

3. **Công thức `perclos` (Percentage of Eyelid Closure):**
   Kết hợp cả hình học (`EAR`) và Blendshape (`eyeBlinkLeft`, `eyeBlinkRight`):
   $$\text{is\_closed}_i = \mathbb{I}\left(\text{EAR}_{\text{calibrated}, i} < 0.21 \;\lor\; \frac{\text{eyeBlinkLeft}_i + \text{eyeBlinkRight}_i}{2} > 0.55\right)$$
   $$\text{perclos} = \frac{\sum_{i=1}^{N_{\text{valid}}} \Delta t_i \cdot \text{is\_closed}_i}{T_{\text{valid}} + \epsilon} \in [0.0, 1.0]$$

4. **Công thức `yawn_ratio`:**
   $$\text{yawn\_ratio} = \frac{\sum_{i=1}^{N_{\text{valid}}} \Delta t_i \cdot \mathbb{I}(\text{MAR}_i > 0.60)}{T_{\text{valid}} + \epsilon} \in [0.0, 1.0]$$

5. **Công thức `gaze_off_center_ratio`:**
   $$\text{gaze\_off\_center\_ratio} = \frac{\sum_{i=1}^{N_{\text{valid}}} \Delta t_i \cdot \mathbb{I}(\text{is\_gaze\_off\_center}_i)}{T_{\text{valid}} + \epsilon} \in [0.0, 1.0]$$

6. **Công thức `blink_rate` (Tần suất chớp mắt chuẩn hóa trên 5 giây):**
   - Sử dụng máy trạng thái có trễ (**Hysteresis State Machine**) để chống nhiễu rung mí mắt:
     - Chuyển từ `OPEN` $\rightarrow$ `CLOSED` tại thời điểm $t_{\text{start}}$ khi $\text{EAR}_{\text{calibrated}} < 0.21$ (hoặc $\text{eyeBlink} > 0.55$).
     - Chuyển từ `CLOSED` $\rightarrow$ `OPEN` tại thời điểm $t_{\text{end}}$ khi $\text{EAR}_{\text{calibrated}} \ge 0.23$ (và $\text{eyeBlink} \le 0.45$).
   - Khoảng đóng mắt $\Delta t_{\text{closure}} = t_{\text{end}} - t_{\text{start}}$ được tính là **1 lần chớp mắt hợp lệ** nếu:
     $$0.05\text{s} \le \Delta t_{\text{closure}} \le 0.40\text{s}$$
     *(Nếu $\Delta t_{\text{closure}} > 0.40\text{s}$, đó là nhắm mắt kéo dài / microsleep, đã được phản ánh trong `perclos`, không tính là chớp mắt).*
   - Chuẩn hóa số lần chớp mắt $N_{\text{blinks}}$ về đúng thang đo cửa sổ $5.0\text{s}$:
     $$\text{blink\_rate} = N_{\text{blinks}} \times \frac{5.0}{T_{\text{valid}} + \epsilon}$$

---

### 2.4. Hiệu chuẩn Frame-level (Baseline Alignment Calibration) & Luật Gatekeeper

1. **Thu thập Baseline cá nhân (3 giây đầu hoặc khi bấm phím `C`):**
   Khi người dùng ngồi thẳng và nhìn tập trung vào tâm màn hình trong 3 giây, hệ thống ghi nhận trung vị (median) các chỉ số thô của người dùng:
   $$\text{user\_base} = \left(\text{ear}_{\text{user\_med}},\; \text{pitch}_{\text{user\_med}},\; \text{yaw}_{\text{user\_med}}\right)$$
2. **Căn chỉnh ở tầng từng khung hình (Frame-level Alignment):**
   Trước khi đưa frame vào bộ đệm 5 giây để tính `perclos`, `blink_rate`, `mean`, `std`, `min`, áp dụng phép tịnh tiến phân phối về tâm của lớp `0 - Focused` trên tập Train (lấy từ `feature_metadata.json`):
   $$\text{ear}_{\text{calibrated}, i} = \text{ear}_{\text{raw}, i} - \text{ear}_{\text{user\_med}} + \text{ear}_{\text{train\_focused\_med}}$$
   $$\text{pitch}_{\text{calibrated}, i} = \text{pitch}_{\text{raw}, i} - \text{pitch}_{\text{user\_med}} + \text{pitch}_{\text{train\_focused\_med}}$$
   $$\text{yaw}_{\text{calibrated}, i} = \text{yaw}_{\text{raw}, i} - \text{yaw}_{\text{user\_med}} + \text{yaw}_{\text{train\_focused\_med}}$$
   Nhờ thực hiện ở tầng frame:
   - Một người có mắt tự nhiên nhỏ ($\text{ear}_{\text{user\_med}} = 0.22$) sẽ được dịch về $\approx 0.28$ (giá trị chuẩn của tập Train), giúp ngưỡng cố định $\text{EAR} < 0.21$ của `perclos` hoạt động chính xác mà không báo động giả.
   - Các đặc trưng độ lệch chuẩn (`ear_std`, `pitch_std`, `yaw_std`) bất biến với phép cộng/trừ hằng số nên giữ nguyên động lực học tự nhiên.
3. **Luật chặn nhiễu (Gatekeeper Rule):**
   - Trong cửa sổ 5 giây, nếu $\text{valid\_frame\_ratio} < 0.50$:
     - **Ở pha Cloud Training:** Loại bỏ hoàn toàn cửa sổ này khỏi tập huấn luyện/kiểm thử để tránh làm bẩn mô hình.
     - **Ở pha Local Inference:** Chặn không cho vector đặc trưng đi vào mô hình ML; lập tức trả về trạng thái đặc biệt `Face_Lost / Distracted` trên HUD.

---

### 2.5. Quy tắc Ánh xạ 3 Nhãn Mục tiêu & Xử lý Mẫu Ngoại lệ

Áp dụng cấu trúc rẽ nhánh ưu tiên nghiêm ngặt (`if - elif - else`) để triệt tiêu xung đột nhãn đa chiều của DAiSEE (`Engagement`, `Boredom`, `Confusion`, `Frustration` $\in \{0, 1, 2, 3\}$) và tích hợp tập Drowsiness ngoài (UTA-RLDD / NTHU-DDD):

```python
if (source == "EXTERNAL_DROWSY") or (source == "DAISEE" and engagement == 0):
    label = 2  # 2 - Drowsy_Disengaged (Ưu tiên 1)
elif (source == "DAISEE") and (boredom >= 2 or engagement == 1):
    label = 1  # 1 - Bored_Distracted (Ưu tiên 2)
elif (source == "EXTERNAL_ALERT") or (source == "DAISEE" and engagement >= 2 and boredom <= 1):
    label = 0  # 0 - Focused (Ưu tiên 3)
else:
    label = None  # Mẫu ngoại lệ -> Loại bỏ (Drop)
```

**Cách xử lý các mẫu ngoại lệ (`label = None`):**
- Trong DAiSEE, với mọi bộ nhãn số nguyên hợp lệ $\text{Engagement}, \text{Boredom} \in \{0, 1, 2, 3\}$, 3 nhánh `if - elif - elif` trên đã phủ kín 100% không gian tổ hợp toán học.
- Tuy nhiên, các mẫu sau sẽ rơi vào nhánh `else` và **bị loại bỏ hoàn toàn + ghi log thống kê**:
  1. Video clip trong thư mục DAiSEE không có dòng tương ứng trong `AllLabels.csv` hoặc giá trị nhãn bị trống (`NaN` / lỗi định dạng).
  2. Mẫu từ tập UTA-RLDD thuộc lớp trung gian mơ hồ (`Low Vigilant` - nhãn gốc `5`), vì chỉ giữ lại lớp `Alert` (nhãn gốc `0` $\rightarrow$ ánh xạ vào `0 - Focused`) và lớp `Drowsy` (nhãn gốc `10` $\rightarrow$ ánh xạ vào `2 - Drowsy_Disengaged`).
  3. Video bị hỏng header, thời lượng thực tế $< 3.0\text{s}$, hoặc có `valid_frame_ratio < 0.5` (lọc ở bước tiền xử lý huấn luyện).

---

## 3. HỢP ĐỒNG DỮ LIỆU (INTERFACE CONTRACT)

### 3.1. Schema chi tiết của `dataset_features.csv` (24 cột cố định)

Mỗi dòng biểu diễn đúng **1 cửa sổ trượt 5.0 giây** (`window_size = 5.0s`, `stride = 2.5s`):

| STT | Tên cột | Kiểu dữ liệu | Nhóm | Mô tả chi tiết & Ràng buộc |
|:---:|:---|:---:|:---|:---|
| 1 | `clip_id` | `string` | Metadata | Tên định danh video gốc (VD: `1100011002`, `rldd_01_10`) |
| 2 | `subject_id` | `string` | Metadata | Mã người tham gia có gắn tiền tố nguồn: `daisee_110001`, `rldd_01` (chống trùng ID khi gộp) |
| 3 | `source_dataset` | `string` | Metadata | Nguồn dữ liệu: `"DAISEE"` hoặc `"UTA_RLDD"` (hoặc `"NTHU_DDD"`) |
| 4 | `window_index` | `int32` | Metadata | Chỉ số thứ tự cửa sổ trượt trong video ($0, 1, 2, \dots$, tối đa 19 với UTA-RLDD) |
| 5 | `valid_frame_ratio` | `float32` | Quality | Tỉ lệ số frame phát hiện mặt thành công $\in [0.0, 1.0]$ |
| 6 | `ear_mean` | `float32` | Mắt (1/5) | Trung bình Eye Aspect Ratio trong cửa sổ 5s |
| 7 | `ear_std` | `float32` | Mắt (2/5) | Độ lệch chuẩn của EAR trong cửa sổ 5s |
| 8 | `ear_min` | `float32` | Mắt (3/5) | Giá trị nhỏ nhất của EAR trong cửa sổ 5s |
| 9 | `perclos` | `float32` | Mắt (4/5) | Tỉ lệ thời gian nhắm mắt ($\text{EAR} < 0.21$ hoặc $\text{eyeBlink} > 0.55$) $\in [0.0, 1.0]$ |
| 10 | `blink_rate` | `float32` | Mắt (5/5) | Số lần chớp mắt hợp lệ chuẩn hóa trên 5.0 giây |
| 11 | `mar_mean` | `float32` | Miệng (1/3) | Trung bình Mouth Aspect Ratio (viền môi trong) |
| 12 | `mar_max` | `float32` | Miệng (2/3) | Giá trị cực đại của MAR trong cửa sổ 5s |
| 13 | `yawn_ratio` | `float32` | Miệng (3/3) | Tỉ lệ thời gian mở miệng ngáp ($\text{MAR} > 0.60$) $\in [0.0, 1.0]$ |
| 14 | `pitch_mean` | `float32` | Tư thế đầu & Gaze (1/7) | Góc gập/ngửa đầu trung bình (độ) |
| 15 | `pitch_std` | `float32` | Tư thế đầu & Gaze (2/7) | Độ lệch chuẩn góc pitch (độ) |
| 16 | `yaw_mean` | `float32` | Tư thế đầu & Gaze (3/7) | Góc quay trái/phải trung bình (độ) |
| 17 | `yaw_std` | `float32` | Tư thế đầu & Gaze (4/7) | Độ lệch chuẩn góc yaw (độ) |
| 18 | `roll_mean` | `float32` | Tư thế đầu & Gaze (5/7) | Góc nghiêng đầu trung bình (độ) |
| 19 | `roll_std` | `float32` | Tư thế đầu & Gaze (6/7) | Độ lệch chuẩn góc roll (độ) |
| 20 | `gaze_off_center_ratio` | `float32` | Tư thế đầu & Gaze (7/7) | Tỉ lệ thời gian đồng tử lệch khỏi vùng trung tâm hốc mắt $\in [0.0, 1.0]$ |
| 21 | `brow_down_mean` | `float32` | Blendshapes (1/3) | Độ nhíu mày trung bình `(browDownLeft + browDownRight) / 2` $\in [0.0, 1.0]$ |
| 22 | `brow_inner_up_mean` | `float32` | Blendshapes (2/3) | Độ nhướn mày trong trung bình `browInnerUp` $\in [0.0, 1.0]$ |
| 23 | `mouth_frown_mean` | `float32` | Blendshapes (3/3) | Độ trễ khóe miệng trung bình `(mouthFrownLeft + mouthFrownRight) / 2` $\in [0.0, 1.0]$ |
| 24 | `label` | `int32` | Target | Nhãn mục tiêu: `0` (Focused), `1` (Bored_Distracted), `2` (Drowsy_Disengaged) |

---

### 3.2. Cấu trúc chuẩn của `feature_metadata.json`

File `feature_metadata.json` được sinh tự động ở cuối Notebook 2 (`02_cloud_model_training.ipynb`) và được nạp ở đầu `src/app/webcam_app.py` để kiểm tra tính toàn vẹn:

```json
{
  "schema_version": "1.0.0",
  "created_at_utc": "2026-11-13T12:00:00Z",
  "model_info": {
    "model_type": "LightGBMClassifier",
    "best_macro_f1_cv": 0.785,
    "use_scaler": true
  },
  "window_config": {
    "window_size_sec": 5.0,
    "stride_sec": 2.5,
    "inference_step_sec": 0.5,
    "min_valid_frame_ratio": 0.5
  },
  "thresholds": {
    "ear_closed_threshold": 0.21,
    "ear_open_hysteresis": 0.23,
    "eye_blink_blendshape_threshold": 0.55,
    "blink_min_duration_sec": 0.05,
    "blink_max_duration_sec": 0.40,
    "mar_yawn_threshold": 0.60,
    "gaze_x_dev_threshold": 0.15,
    "gaze_y_dev_threshold": 0.18
  },
  "feature_columns": [
    "ear_mean",
    "ear_std",
    "ear_min",
    "perclos",
    "blink_rate",
    "mar_mean",
    "mar_max",
    "yawn_ratio",
    "pitch_mean",
    "pitch_std",
    "yaw_mean",
    "yaw_std",
    "roll_mean",
    "roll_std",
    "gaze_off_center_ratio",
    "brow_down_mean",
    "brow_inner_up_mean",
    "mouth_frown_mean"
  ],
  "calibration_reference_class_0": {
    "focused_median": {
      "ear": 0.284,
      "pitch": -2.15,
      "yaw": 0.12,
      "roll": 0.05,
      "mar": 0.042
    },
    "focused_mean": {
      "ear": 0.281,
      "pitch": -2.30,
      "yaw": 0.18,
      "roll": 0.08,
      "mar": 0.048
    }
  },
  "class_mapping": {
    "0": "Focused",
    "1": "Bored_Distracted",
    "2": "Drowsy_Disengaged"
  },
  "environment_versions": {
    "python": "3.10.14",
    "numpy": "1.26.4",
    "scipy": "1.13.1",
    "scikit-learn": "1.5.1",
    "xgboost": "2.1.1",
    "lightgbm": "4.5.0",
    "mediapipe": "0.10.14"
  }
}
```

---

## 4. LỘ TRÌNH TRIỂN KHAI CHI TIẾT 4 PHASES

### Phase 1: Xây dựng Core Feature Extractor & Kiểm thử Local (`src/core/feature_extractor.py`)
- **Mục tiêu:** Hoàn thiện module lõi tính toán 18 đặc trưng đảm bảo chạy độc lập, chuẩn hóa thời gian thực (FPS-agnostic) và hỗ trợ Frame-level Calibration.
- **Công việc chi tiết:**
  1. Thiết kế các dataclass `FrameFeatures` (lưu thông tin từng frame: `timestamp_sec`, `valid`, `ear`, `mar`, `pitch`, `yaw`, `roll`, `is_gaze_off`, `eye_blink_score`, `brow_down`, `brow_inner_up`, `mouth_frown`) và `WindowFeatures` (18 đặc trưng chuẩn).
  2. Cài đặt hàm trích xuất mức frame từ kết quả `FaceLandmarkerResult` của MediaPipe (`extract_frame_features`) và hàm tổng hợp cửa sổ 5 giây (`aggregate_window_features`).
  3. Cài đặt cơ chế `apply_frame_calibration(frame_feat, user_baseline, train_reference)` ngay trước khi đẩy vào hàm tổng hợp cửa sổ.
  4. Viết script kiểm thử `scripts/test_extractor_local.py` đọc 1 video mẫu hoặc webcam trong 10 giây, in ra bảng 18 đặc trưng, kiểm tra tốc độ xử lý (ms/frame) và xác nhận không có giá trị `NaN`/`Inf`.

### Phase 2: Cloud Pipeline – Trích xuất Đặc trưng Đa tiến trình trên Kaggle/Colab (`notebooks/01_kaggle_feature_extraction.ipynb`)
- **Mục tiêu:** Trích xuất toàn bộ tập DAiSEE + UTA-RLDD (hoặc NTHU-DDD RGB) ra file `dataset_features.csv` an toàn, không treo tiến trình, không tràn RAM.
- **Công việc chi tiết:**
  1. **Quản lý danh sách Video & Chống Domain Shift / Imbalance:**
     - Quét tập DAiSEE và tập UTA-RLDD, gắn tiền tố `daisee_` và `rldd_` vào `subject_id`.
     - Từ UTA-RLDD, lấy đồng thời cả video lớp `Alert` (gán nhãn `0 - Focused`) và lớp `Drowsy` (gán nhãn `2 - Drowsy_Disengaged`).
     - Với mỗi video dài của UTA-RLDD (~10 phút), lấy mẫu đều đặn tối đa **20 cửa sổ 5 giây / video** (tương đương 100 giây đại diện trải đều từ đầu đến cuối video) để cân bằng số lượng cửa sổ với các clip 10 giây của DAiSEE (3 cửa sổ / clip).
  2. **Thiết kế Đa tiến trình an toàn (`concurrent.futures.ProcessPoolExecutor`):**
     - **Tuyệt đối không import/khởi tạo `FaceLandmarker` ở tiến trình cha** trước khi `fork` worker nhằm tránh lỗi C++ gRPC/OpenGL/Thread deadlock.
     - Trong hàm `_worker_init(model_path)`: mỗi worker khởi tạo duy nhất 1 đối tượng `FaceLandmarker` (`BaseOptions(delegate=CPU)`, `running_mode=VisionTaskRunningMode.VIDEO`, `output_face_blendshapes=True`, `output_facial_transformation_matrixes=True`) và biến toàn cục `_worker_timestamp_ms = 0`.
     - Duy trì chuỗi thời gian tăng đơn điệu nghiêm ngặt (`_worker_timestamp_ms`) xuyên suốt mọi video do worker đó xử lý:
       - Giữa các frame trong cùng 1 video: cộng thêm $\max(1, \text{round}(\Delta t_{\text{frame}} \times 1000))\text{ ms}$.
       - Khi worker chuyển sang một video mới: cộng bước nhảy **`_worker_timestamp_ms += 10000` (+10,000 ms)** để MediaPipe tự động xóa lịch sử bộ lọc làm mượt chuyển động của khuôn mặt ở video trước mà không cần khởi tạo lại `FaceLandmarker` (chống Memory Leak).
  3. **Cơ chế Checkpoint định kỳ:**
     - Chia tổng số video thành các lô (chunks, mỗi lô 200 video). Sau mỗi lô, ghi nối tiếp (`mode='a'`) vào `dataset_features_checkpoint.csv` và lưu danh sách `processed_clips.txt` để nếu Kaggle hết giờ (12h) có thể chạy tiếp từ điểm dừng.

### Phase 3: Cloud Pipeline – Huấn luyện Mô hình, Tối ưu Optuna & Đóng gói (`notebooks/02_cloud_model_training.ipynb`)
- **Mục tiêu:** Huấn luyện mô hình Tabular ML chuẩn học thuật, chống rò rỉ dữ liệu người dùng (Subject Leakage) và xuất bộ tạo phẩm hoàn chỉnh.
- **Công việc chi tiết:**
  1. **Tiền xử lý & EDA:**
     - Đọc `dataset_features.csv`, lọc bỏ các dòng có `valid_frame_ratio < 0.5`.
     - Thống kê phân phối 3 lớp (`0 - Focused`, `1 - Bored_Distracted`, `2 - Drowsy_Disengaged`) theo từng nguồn dữ liệu, vẽ biểu đồ tương quan và phân phối đặc trưng.
  2. **Chia tập dữ liệu chống Data Leakage:**
     - Tách tập Hold-out Test (15%–20% tổng số người dùng) bằng `GroupShuffleSplit` theo cột `subject_id` (kết hợp phân tầng theo nhãn chủ đạo của subject).
     - Trên tập Train (80%–85%), sử dụng `StratifiedGroupKFold(n_splits=5, groups=subject_id)` để đánh giá chéo. Tuyệt đối không để các cửa sổ của cùng một `subject_id` nằm ở cả Train và Validation/Test.
  3. **Tính toán Tham chiếu Calibration & Chuẩn hóa:**
     - Tính giá trị `median` và `mean` của các đặc trưng gốc (`ear_mean`, `pitch_mean`, `yaw_mean`, `roll_mean`, `mar_mean`) trên các mẫu thuộc lớp `0 - Focused` của **tập Train** để lưu vào `calibration_reference_class_0` trong `feature_metadata.json`.
     - Fit `RobustScaler` / `StandardScaler` chỉ trên tập Train.
  4. **Xử lý mất cân bằng & Tối ưu Hyperparameters với Optuna:**
     - Áp dụng SMOTE (chỉ bên trong từng fold huấn luyện thông qua `imblearn.pipeline.Pipeline`) hoặc tinh chỉnh trọng số lớp (`class_weight='balanced'` / `sample_weight`).
     - So sánh 3 thuật toán: **Random Forest**, **XGBoost**, **LightGBM**.
     - Dùng **Optuna** (50–100 trials) tối ưu hàm mục tiêu **Macro-F1 Score** trung bình qua 5 folds của `StratifiedGroupKFold`.
  5. **Đánh giá Học thuật & Đóng gói Tạo phẩm (Artifacts):**
     - Xuất báo cáo trên tập Hold-out Test: Classification Report (Precision, Recall, F1-score từng lớp, Macro-F1), Confusion Matrix (chuẩn hóa & số lượng), đường cong Multi-class ROC-AUC (One-vs-Rest), và biểu đồ giải thích mô hình **SHAP Summary Plot** + Feature Importance.
     - Đóng gói và xuất 4 file: `best_model.pkl`, `scaler.pkl`, `feature_metadata.json`, `requirements_inference.txt`.

### Phase 4: Ứng dụng Local Real-time Inference (`src/app/`)
- **Mục tiêu:** Xây dựng ứng dụng Desktop (Desktop Webcam App) chạy mượt theo thời gian thực trên CPU máy cá nhân với đầy đủ cơ chế hiệu chuẩn, chống nhiễu và giao diện HUD trực quan.
- **Công việc chi tiết:**
  1. **Kiểm tra Hợp đồng Khởi động (Startup Contract Validation):**
     - Nạp `feature_metadata.json`, đối chiếu danh sách 18 cột với `FEATURE_COLUMNS` trong `src/core/feature_extractor.py`.
     - Kiểm tra phiên bản `scikit-learn`, `numpy`, `xgboost`/`lightgbm` ở máy local so với `environment_versions` trong JSON; hiển thị cảnh báo rõ ràng nếu lệch phiên bản trước khi nạp `scaler.pkl` và `best_model.pkl`.
  2. **Luồng xử lý Thời gian thực & Bộ đệm Trượt:**
     - Đọc webcam qua OpenCV, gọi `FaceLandmarker.detect_for_video` với timestamp thực `int(time.perf_counter() * 1000)`.
     - Lưu trữ lịch sử `FrameFeatures` trong `collections.deque` (giữ các frame trong khoảng $[t_{\text{now}} - 5.0\text{s},\; t_{\text{now}}]$).
  3. **Tích hợp Calibration, Gatekeeper & EMA Smoothing:**
     - Trong 3 giây đầu tiên (hoặc ngay khi người dùng nhấn phím `C`), thu thập `user_baseline` và áp dụng hiệu chuẩn frame-level cho mọi frame tiếp theo.
     - Mỗi `0.5s`, trích xuất cửa sổ 5 giây hiện tại:
       - Nếu `valid_frame_ratio < 0.5`: kích hoạt trạng thái `Face_Lost / Distracted` (Gatekeeper Rule).
       - Nếu `valid_frame_ratio >= 0.5`: chuẩn hóa 18 đặc trưng qua `scaler.pkl`, dự đoán vector xác suất $\vec{p}_t = [p_0, p_1, p_2]$ và làm mượt bằng **Exponential Moving Average**:
         $$\vec{s}_t = \alpha \cdot \vec{p}_t + (1 - \alpha) \cdot \vec{s}_{t-1} \quad (\alpha = 0.35)$$
  4. **Giao diện HUD & Cảnh báo Âm thanh:**
     - Vẽ viền mắt, đồng tử, trục 3D hướng đầu (`pitch`, `yaw`, `roll`), bảng thông số thời gian thực (`EAR`, `MAR`, `PERCLOS`, `FPS`).
     - Hiển thị nhãn trạng thái hiện tại với mã màu trực quan (Xanh lá: `Focused`, Vàng cam: `Bored_Distracted`, Đỏ: `Drowsy_Disengaged` / `Face_Lost`), thanh điểm tập trung tích lũy (`Focus Score` 0–100%).
     - Kích hoạt luồng âm thanh cảnh báo không chặn (non-blocking thread) nếu trạng thái `Drowsy_Disengaged` hoặc `Face_Lost` duy trì liên tục vượt ngưỡng thời gian quy định (ví dụ $\ge 3.0\text{s}$).

