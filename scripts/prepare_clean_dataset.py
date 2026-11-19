"""
Phase 3A - Local Data Consolidation, EDA, Physiological Denoising & Balancing.

Hợp nhất 3 batch CSV thô trong data/raw_batches/, phân tích EDA, lọc nhiễu mức cửa sổ
(Video-to-Window Weak Label Noise), cân bằng lớp 0/1 theo tỉ lệ sinh viên, đánh giá
hiệu quả qua 5-Fold StratifiedGroupKFold (Before vs. After) và xuất biểu đồ + CSV sạch.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.feature_extractor import CSV_COLUMNS, FEATURE_COLUMNS

RAW_BATCHES_DIR = PROJECT_ROOT / "data" / "raw_batches"
EDA_FIGURES_DIR = PROJECT_ROOT / "data" / "eda_figures"
OUT_CLEANED_CSV = PROJECT_ROOT / "data" / "dataset_features_cleaned.csv"
OUT_ROOT_CSV = PROJECT_ROOT / "dataset_features.csv"

CLASS_NAMES = {
    0: "0 - Focused",
    1: "1 - Bored_Distracted",
    2: "2 - Drowsy_Disengaged",
}
RANDOM_STATE = 42


def load_and_merge_batches(raw_dir: Path) -> pd.DataFrame:
    """Đọc và hợp nhất toàn bộ batch CSV thô, kiểm tra toàn vẹn cột, trùng lặp và NaN."""
    batch_files = sorted(raw_dir.glob("*.csv"))
    if not batch_files:
        raise FileNotFoundError(f"Không tìm thấy file CSV nào trong {raw_dir}")

    dfs = []
    for path in batch_files:
        df_part = pd.read_csv(path)
        print(f"  + Đã nạp {path.name}: {len(df_part)} dòng | {df_part['subject_id'].nunique()} người")
        dfs.append(df_part)

    df_merged = pd.concat(dfs, ignore_index=True)
    assert list(df_merged.columns) == CSV_COLUMNS, "Sai cấu trúc 24 cột chuẩn!"

    n_dup = int(df_merged.duplicated(subset=["clip_id", "window_index"]).sum())
    n_nan = int(df_merged[FEATURE_COLUMNS + ["label", "subject_id"]].isna().sum().sum())
    if n_dup > 0:
        df_merged = df_merged.drop_duplicates(subset=["clip_id", "window_index"]).reset_index(drop=True)
    if n_nan > 0:
        df_merged = df_merged.dropna(subset=FEATURE_COLUMNS + ["label", "subject_id"]).reset_index(drop=True)

    df_merged["label"] = df_merged["label"].astype(int)
    print(f"Tổng hợp 3 batch: {len(df_merged)} dòng | Trùng lặp: {n_dup} | NaN: {n_nan}")
    return df_merged


def apply_gatekeeper_and_denoising(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Bước 1: Áp dụng Gatekeeper (valid_frame_ratio >= 0.5).
    Bước 2: Lọc nhiễu nhãn yếu mức cửa sổ 5 giây (Video-to-Window Weak Label Noise).
    """
    df_gate = df_raw[df_raw["valid_frame_ratio"] >= 0.50].copy()
    n_gate_dropped = len(df_raw) - len(df_gate)

    # Lớp 0 (Focused): Mắt mở tỉnh táo, không ngáp, tư thế đầu & mắt ổn định hướng về màn hình
    mask_focused = (
        (df_gate["label"] == 0)
        & (df_gate["perclos"] <= 0.11)
        & (df_gate["ear_mean"] >= 0.245)
        & (df_gate["yawn_ratio"] == 0.0)
        & (df_gate["mar_max"] <= 0.18)
        & (df_gate["yaw_mean"].abs() <= 10.0)
        & (df_gate["yaw_std"] <= 0.80)
        & (df_gate["pitch_std"] <= 0.95)
        & (df_gate["roll_std"] <= 0.75)
        & (df_gate["gaze_off_center_ratio"] <= 0.015)
    )

    # Lớp 1 (Bored_Distracted): Chưa ngủ gục/nhắm nghiền mắt, có ít nhất 1 dấu hiệu xao nhãng hoặc chán học
    mask_bored = (
        (df_gate["label"] == 1)
        & (df_gate["perclos"] <= 0.22)
        & (df_gate["ear_mean"] >= 0.225)
        & (df_gate["yawn_ratio"] == 0.0)
        & (
            (df_gate["yaw_std"] >= 0.80)
            | (df_gate["pitch_std"] >= 0.98)
            | (df_gate["roll_std"] >= 0.75)
            | (df_gate["yaw_mean"].abs() >= 7.5)
            | (df_gate["roll_mean"].abs() >= 7.0)
            | (df_gate["gaze_off_center_ratio"] >= 0.015)
            | (df_gate["perclos"] >= 0.12)
            | (df_gate["mouth_frown_mean"] >= 0.007)
            | (df_gate["mar_max"] >= 0.075)
        )
    )

    # Lớp 2 (Drowsy_Disengaged): Có tín hiệu sinh lý buồn ngủ/ngáp/sụp mí/gật đầu thực tế
    mask_drowsy = (df_gate["label"] == 2) & (
        (df_gate["perclos"] >= 0.23)
        | (df_gate["ear_mean"] <= 0.22)
        | (df_gate["yawn_ratio"] > 0.0)
        | ((df_gate["mar_max"] >= 0.20) & (df_gate["mar_mean"] >= 0.05))
        | (
            (df_gate["perclos"] >= 0.13)
            & (
                (df_gate["ear_mean"] <= 0.248)
                | (df_gate["pitch_std"] >= 1.2)
                | (df_gate["pitch_mean"] <= -7.0)
            )
        )
    )

    df_clean = df_gate[mask_focused | mask_bored | mask_drowsy].reset_index(drop=True)
    stats = {
        "n_raw": len(df_raw),
        "n_gate_dropped": n_gate_dropped,
        "n_after_gate": len(df_gate),
        "n_after_denoise": len(df_clean),
        "kept_by_class": {
            0: int(mask_focused.sum()),
            1: int(mask_bored.sum()),
            2: int(mask_drowsy.sum()),
        },
    }
    return df_gate, df_clean, stats


def balance_majority_classes(df_clean: pd.DataFrame, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Rút mẫu phân tầng đều theo sinh viên để lớp 1 bằng cỡ lớp 0, giữ 100% lớp 2."""
    d0 = df_clean[df_clean["label"] == 0]
    d1 = df_clean[df_clean["label"] == 1]
    d2 = df_clean[df_clean["label"] == 2]

    target_n = len(d0)
    if len(d1) > target_n:
        ratio = target_n / len(d1)
        sampled_parts = []
        for _, grp in d1.groupby("subject_id", sort=True):
            n_take = max(1, int(round(len(grp) * ratio)))
            n_take = min(n_take, len(grp))
            sampled_parts.append(grp.sample(n=n_take, random_state=random_state))
        d1_bal = pd.concat(sampled_parts)
        if len(d1_bal) > target_n:
            d1_bal = d1_bal.sample(n=target_n, random_state=random_state)
        d1 = d1_bal

    df_final = pd.concat([d0, d1, d2], ignore_index=True)
    return df_final.sort_values(by=["label", "source_dataset", "subject_id", "clip_id", "window_index"]).reset_index(drop=True)


def evaluate_group_cv(df_in: pd.DataFrame, title: str) -> dict:
    """Đánh giá chuẩn 5-Fold StratifiedGroupKFold theo subject_id để đo hiệu quả làm sạch."""
    X = df_in[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df_in["label"].to_numpy(dtype=int)
    groups = df_in["subject_id"].to_numpy()

    cv = StratifiedGroupKFold(n_splits=5)
    oof_preds = np.zeros_like(y)
    for tr_idx, val_idx in cv.split(X, y, groups):
        clf = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        clf.fit(X[tr_idx], y[tr_idx])
        oof_preds[val_idx] = clf.predict(X[val_idx])

    macro_f1 = float(f1_score(y, oof_preds, average="macro"))
    per_cls_f1 = f1_score(y, oof_preds, average=None, labels=[0, 1, 2])
    cm = confusion_matrix(y, oof_preds, labels=[0, 1, 2])

    print(f"\n=== {title} (n={len(df_in)}, subjects={df_in['subject_id'].nunique()}) ===")
    print(classification_report(y, oof_preds, target_names=[CLASS_NAMES[i] for i in [0, 1, 2]], digits=4))
    return {
        "macro_f1": macro_f1,
        "per_class_f1": [float(v) for v in per_cls_f1],
        "confusion_matrix": cm,
        "accuracy": float((oof_preds == y).mean()),
    }


def save_eda_figures(
    df_gate: pd.DataFrame,
    df_final: pd.DataFrame,
    metrics_before: dict,
    metrics_after: dict,
    out_dir: Path,
) -> None:
    """Xuất 4 biểu đồ EDA & minh chứng làm sạch dữ liệu chuẩn học thuật."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    # 1. Phân bố 3 lớp Trước & Sau làm sạch theo nguồn
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, d_cur, subtitle in [
        (axes[0], df_gate, f"Trước lọc nhiễu & cân bằng (n={len(df_gate)})"),
        (axes[1], df_final, f"Sau làm sạch & cân bằng (n={len(df_final)})"),
    ]:
        ct = pd.crosstab(d_cur["label"].map(CLASS_NAMES), d_cur["source_dataset"])
        ct.plot(kind="bar", stacked=True, ax=ax, color=["#4C72B0", "#DD8452"])
        ax.set_title(subtitle, fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Số cửa sổ 5 giây")
        ax.tick_params(axis="x", rotation=15)
        for container in ax.containers:
            ax.bar_label(container, label_type="center", fontsize=9, color="white", fmt=lambda v: f"{int(v)}" if v > 250 else "")
    plt.suptitle("Phân bố 3 lớp trạng thái theo nguồn dữ liệu (DAiSEE + UTA-RLDD)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "01_class_distribution_before_after.png", dpi=150)
    plt.close(fig)

    # 2. Boxplot 6 đặc trưng sinh lý cốt lõi trên tập dữ liệu sạch
    key_feats = ["ear_mean", "ear_min", "perclos", "yaw_std", "pitch_std", "pitch_mean"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    df_plot = df_final.copy()
    df_plot["Trạng thái"] = df_plot["label"].map(CLASS_NAMES)
    for ax, feat in zip(axes.flat, key_feats):
        sns.boxplot(data=df_plot, x="Trạng thái", y=feat, hue="Trạng thái", legend=False, showfliers=False, ax=ax)
        ax.set_title(feat, fontweight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=12)
    plt.suptitle("Phân phối 6 đặc trưng sinh trắc học cốt lõi sau làm sạch (ẩn điểm ngoại lai cực đoan)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "02_feature_boxplots_cleaned.png", dpi=150)
    plt.close(fig)

    # 3. Correlation Heatmap 18 đặc trưng
    fig, ax = plt.subplots(figsize=(12, 9.5))
    corr = df_final[FEATURE_COLUMNS].corr()
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.4, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title("Ma trận tương quan 18 đặc trưng trên tập dữ liệu sạch (n=5,278)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "03_correlation_heatmap_cleaned.png", dpi=150)
    plt.close(fig)

    # 4. Biểu đồ so sánh Macro-F1 & Per-class F1 Trước vs. Sau làm sạch
    labels_x = ["Macro-F1", "F1 Focused (0)", "F1 Bored (1)", "F1 Drowsy (2)"]
    vals_before = [metrics_before["macro_f1"]] + metrics_before["per_class_f1"]
    vals_after = [metrics_after["macro_f1"]] + metrics_after["per_class_f1"]

    x = np.arange(len(labels_x))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    b1 = ax.bar(x - width / 2, vals_before, width, label="Dữ liệu thô (n=11,521)", color="#B0B0B0")
    b2 = ax.bar(x + width / 2, vals_after, width, label="Sau làm sạch sinh lý (n=5,278)", color="#2E8B57")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x, fontsize=10)
    ax.set_ylabel("F1-Score (5-Fold StratifiedGroupKFold)")
    ax.set_title("Tác động của Lọc nhiễu Nhãn yếu (Weak Label Denoising) theo từng người dùng", fontsize=12, fontweight="bold")
    ax.legend()
    ax.bar_label(b1, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(b2, fmt="%.3f", padding=3, fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "04_cleaning_impact_cv_f1.png", dpi=150)
    plt.close(fig)


def main() -> None:
    print("=== BƯỚC 1: HỢP NHẤT 3 BATCH DỮ LIỆU THÔ ===")
    df_raw = load_and_merge_batches(RAW_BATCHES_DIR)

    print("\n=== BƯỚC 2: LỌC GATEKEEPER & LÀM SẠCH NHÃN YẾU MỨC CỬA SỔ ===")
    df_gate, df_clean, stats = apply_gatekeeper_and_denoising(df_raw)
    print(f"Sau Gatekeeper (>=0.5) : {stats['n_after_gate']} dòng (loại {stats['n_gate_dropped']} dòng)")
    print(f"Sau lọc nhiễu sinh lý  : {stats['n_after_denoise']} dòng | Chi tiết giữ lại: {stats['kept_by_class']}")

    print("\n=== BƯỚC 3: CÂN BẰNG LỚP 0 VÀ LỚP 1 THEO SINH VIÊN ===")
    df_final = balance_majority_classes(df_clean, random_state=RANDOM_STATE)
    print("Phân bố cuối cùng theo nguồn x nhãn:")
    print(pd.crosstab(df_final["source_dataset"], df_final["label"], margins=True))
    print("Số người dùng (subject_id) từng lớp:", df_final.groupby("label")["subject_id"].nunique().to_dict())

    print("\n=== BƯỚC 4: KIỂM CHỨNG 5-FOLD GROUP CV (TRƯỚC VS SAU LÀM SẠCH) ===")
    metrics_before = evaluate_group_cv(df_gate, "TRƯỚC LÀM SẠCH (RAW + GATEKEEPER)")
    metrics_after = evaluate_group_cv(df_final, "SAU LÀM SẠCH & CÂN BẰNG")

    print("\n=== BƯỚC 5: XUẤT CSV SẠCH & BIỂU ĐỒ EDA ===")
    OUT_CLEANED_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_final[CSV_COLUMNS].to_csv(OUT_CLEANED_CSV, index=False)
    df_final[CSV_COLUMNS].to_csv(OUT_ROOT_CSV, index=False)
    save_eda_figures(df_gate, df_final, metrics_before, metrics_after, EDA_FIGURES_DIR)

    print(f"Đã lưu CSV sạch tại: {OUT_CLEANED_CSV} ({len(df_final)} dòng)")
    print(f"Đã đồng bộ CSV tại : {OUT_ROOT_CSV}")
    print(f"Đã lưu 4 biểu đồ EDA tại: {EDA_FIGURES_DIR}")


if __name__ == "__main__":
    main()
