"""
Script Step 03: Tổng hợp batch UTA-RLDD V2, áp Gatekeeper mù nhãn (valid_frame_ratio >= 0.50)
và xuất báo cáo kiểm toán toàn diện Zero Leakage.

Đầu ra mặc định:
- data/dataset_features_cleaned.csv  (đúng 33 cột Schema v2 chuẩn fe.CSV_COLUMNS)
- data/dataset_audit_report.json     (kiểm toán toàn vẹn, True Raw EAR, R2_subject vs R2_label, 5-fold homogeneity)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.core.feature_extractor as fe


def _configure_utf8_stdio() -> None:
    """Ép stdout/stderr dùng UTF-8 để tránh UnicodeEncodeError trên Windows cp1252."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def load_and_validate_batches(input_dir: Path, pattern: str = "*.csv") -> tuple[pd.DataFrame, list[str]]:
    """Nạp toàn bộ file CSV batch khớp pattern và kiểm tra hợp đồng đúng 33 cột fe.CSV_COLUMNS."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục input: {input_dir}")

    csv_files = sorted(p for p in input_dir.glob(pattern) if p.is_file())
    if not csv_files:
        raise FileNotFoundError(f"Không có file CSV nào khớp '{pattern}' trong {input_dir}")

    frames: list[pd.DataFrame] = []
    source_names: list[str] = []
    for path in csv_files:
        df_part = pd.read_csv(path)
        if list(df_part.columns) != fe.CSV_COLUMNS:
            raise ValueError(
                f"File {path.name} sai hợp đồng Schema v2 ({len(df_part.columns)} cột): "
                f"kỳ vọng {fe.CSV_COLUMNS}, nhận {list(df_part.columns)}"
            )
        frames.append(df_part)
        source_names.append(path.name)

    df_raw = pd.concat(frames, ignore_index=True)
    return df_raw, source_names


def apply_blind_cleaning(df_raw: pd.DataFrame, min_valid_ratio: float = 0.50) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Làm sạch mù nhãn (Zero Leakage):
    1. Ép kiểu số học & loại bỏ dòng chứa NaN/Inf (nếu có).
    2. Khử trùng lặp theo (clip_id, window_index), giữ bản ghi có valid_frame_ratio cao nhất.
    3. Áp duy nhất Gatekeeper mù nhãn: valid_frame_ratio >= min_valid_ratio.
    """
    df = df_raw.copy()
    raw_rows = int(len(df))

    string_cols = {"clip_id", "subject_id", "source_dataset"}
    numeric_cols = [c for c in fe.CSV_COLUMNS if c not in string_cols]

    for col in string_cols:
        df[col] = df[col].astype(str).str.strip()
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    finite_mask = np.isfinite(df[numeric_cols].to_numpy(dtype=np.float64)).all(axis=1)
    non_empty_id = (df["clip_id"] != "") & (df["subject_id"] != "")
    valid_numeric_mask = finite_mask & non_empty_id
    dropped_nan_inf = int((~valid_numeric_mask).sum())
    df = df.loc[valid_numeric_mask].copy()

    # Khử trùng lặp tất định theo (clip_id, window_index), ưu tiên valid_frame_ratio cao nhất
    before_dedup = int(len(df))
    df = df.sort_values(
        by=["clip_id", "window_index", "valid_frame_ratio"],
        ascending=[True, True, False],
        kind="mergesort",
    )
    df = df.drop_duplicates(subset=["clip_id", "window_index"], keep="first")
    dropped_duplicates = before_dedup - int(len(df))

    # Gatekeeper mù nhãn duy nhất
    before_gate = int(len(df))
    df = df.loc[df["valid_frame_ratio"] >= float(min_valid_ratio)].copy()
    dropped_low_valid = before_gate - int(len(df))

    df["fold_id"] = df["fold_id"].astype(int)
    df["window_index"] = df["window_index"].astype(int)
    df["label"] = df["label"].astype(int)

    bad_labels = set(df["label"].unique()) - {0, 1, 2}
    if bad_labels:
        raise ValueError(f"Phát hiện nhãn ngoài tập UTA-RLDD {{0, 1, 2}}: {sorted(bad_labels)}")

    df = df.sort_values(
        by=["fold_id", "subject_id", "label", "window_index"],
        kind="mergesort",
    ).reset_index(drop=True)
    df = df[fe.CSV_COLUMNS]

    cleaning_stats = {
        "raw_rows": raw_rows,
        "dropped_nan_inf_rows": dropped_nan_inf,
        "dropped_duplicate_rows": dropped_duplicates,
        "dropped_low_valid_ratio_rows": dropped_low_valid,
        "clean_rows": int(len(df)),
    }
    return df, cleaning_stats


def reconstruct_true_raw_ear(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """
    Khôi phục chính xác ear_std_raw, ear_min_raw, ear_p10_raw từ scale = REF_EAR / clip(ear_base, 0.12, 0.45)
    để phục vụ kiểm toán Ablation Study công bằng mà không thay đổi 33 cột của dataset sạch.
    """
    scale = fe.REF_EAR / np.clip(
        df["ear_base"].to_numpy(dtype=np.float64),
        fe.EAR_BASE_CLIP_MIN,
        fe.EAR_BASE_CLIP_MAX,
    )
    recon_ear_mean_raw = df["ear_mean"].to_numpy(dtype=np.float64) / scale
    max_abs_err = float(np.max(np.abs(recon_ear_mean_raw - df["ear_mean_raw"].to_numpy(dtype=np.float64))))

    df_raw_ear = pd.DataFrame(
        {
            "ear_std_raw": df["ear_std"].to_numpy(dtype=np.float64) / scale,
            "ear_min_raw": df["ear_min"].to_numpy(dtype=np.float64) / scale,
            "ear_p10_raw": df["ear_p10"].to_numpy(dtype=np.float64) / scale,
        },
        index=df.index,
    )
    return df_raw_ear, max_abs_err


def compute_eta_squared(values: np.ndarray, groups: pd.Series) -> tuple[float, float]:
    """
    Tính ANOVA eta-squared (R^2 = SS_between / SS_total) và R^2_adj theo bậc tự do
    để đo tỷ lệ phương sai của đặc trưng bị giải thích bởi group (subject_id hoặc label).
    """
    y = np.asarray(values, dtype=np.float64)
    n = int(len(y))
    if n == 0:
        return 0.0, 0.0
    grand_mean = float(np.mean(y))
    ss_tot = float(np.sum((y - grand_mean) ** 2))
    if ss_tot <= 1e-12:
        return 0.0, 0.0

    grouped = pd.Series(y).groupby(groups.reset_index(drop=True))
    counts = grouped.size().to_numpy(dtype=np.float64)
    means = grouped.mean().to_numpy(dtype=np.float64)
    ss_between = float(np.sum(counts * ((means - grand_mean) ** 2)))

    r2 = float(np.clip(ss_between / ss_tot, 0.0, 1.0))
    k = len(counts)
    r2_adj = float(1.0 - (1.0 - r2) * (n - 1) / (n - k)) if n > k > 1 else r2
    return r2, r2_adj


def build_audit_report(
    df_clean: pd.DataFrame,
    cleaning_stats: dict[str, int],
    source_files: list[str],
    min_valid_ratio: float,
) -> dict[str, Any]:
    """Chạy toàn bộ khẳng định kiểm toán và tổng hợp báo cáo JSON chi tiết."""
    assert list(df_clean.columns) == fe.CSV_COLUMNS
    assert int(df_clean.isna().sum().sum()) == 0
    assert int(df_clean.duplicated(subset=["clip_id", "window_index"]).sum()) == 0
    assert float(df_clean["valid_frame_ratio"].min()) >= float(min_valid_ratio)

    # Kiểm định subject-disjoint trên 5 official folds
    folds_per_subject = df_clean.groupby("subject_id")["fold_id"].nunique()
    if int((folds_per_subject != 1).sum()) != 0:
        bad_subjs = folds_per_subject[folds_per_subject != 1].to_dict()
        raise AssertionError(f"Rò rỉ subject giữa các Fold: {bad_subjs}")

    # Kiểm định ear_base bất biến trong từng subject
    ear_base_std_by_subj = df_clean.groupby("subject_id")["ear_base"].std(ddof=0).fillna(0.0)
    max_ear_base_within_std = float(ear_base_std_by_subj.max())
    if max_ear_base_within_std > 1e-8:
        raise AssertionError(f"ear_base không hằng định trong từng subject (max std={max_ear_base_within_std})")

    df_raw_ear, raw_ear_max_abs_err = reconstruct_true_raw_ear(df_clean)
    if raw_ear_max_abs_err > 1e-12:
        raise AssertionError(f"Sai số khôi phục True Raw EAR vượt ngưỡng: {raw_ear_max_abs_err}")

    # Độ phủ fold x label & kiểm tra clip thiếu
    ct_rows = pd.crosstab(df_clean["fold_id"], df_clean["label"])
    ct_subjs = df_clean.pivot_table(
        index="fold_id", columns="label", values="subject_id", aggfunc="nunique", fill_value=0
    )
    subjects_per_fold = df_clean.groupby("fold_id")["subject_id"].nunique()

    subj_fold_map = df_clean.groupby("subject_id")["fold_id"].first().to_dict()
    incomplete_clips: list[dict[str, Any]] = []
    for sid in sorted(subj_fold_map.keys()):
        fid = int(subj_fold_map[sid])
        for lbl in (0, 1, 2):
            sub = df_clean[(df_clean["subject_id"] == sid) & (df_clean["label"] == lbl)]
            cnt = int(len(sub))
            if cnt != 30:
                present = set(int(x) for x in sub["window_index"].tolist())
                incomplete_clips.append(
                    {
                        "subject_id": sid,
                        "fold_id": fid,
                        "label": lbl,
                        "clip_id": f"{sid}_{lbl}",
                        "window_count": cnt,
                        "missing_window_indices": sorted(set(range(30)) - present),
                    }
                )

    # Thống kê ear_base trên từng subject duy nhất
    subj_base = df_clean.groupby("subject_id")["ear_base"].first()
    ear_base_stats = {
        "n_subjects": int(len(subj_base)),
        "min": float(subj_base.min()),
        "p25": float(subj_base.quantile(0.25)),
        "median": float(subj_base.median()),
        "mean": float(subj_base.mean()),
        "std": float(subj_base.std(ddof=1)),
        "p75": float(subj_base.quantile(0.75)),
        "max": float(subj_base.max()),
        "n_exact_ref_ear_0280": int(np.isclose(subj_base, fe.REF_EAR, atol=1e-6).sum()),
        "n_outside_clip_bounds": int(((subj_base < fe.EAR_BASE_CLIP_MIN) | (subj_base > fe.EAR_BASE_CLIP_MAX)).sum()),
        "max_within_subject_std": max_ear_base_within_std,
    }

    # Gắn cờ ngoại lai cực trị (không xóa theo nhãn!)
    ext_mask = (df_clean["mar_max"] > 1.5) | (df_clean["ear_std"] > 0.25)
    extreme_outliers = [
        {
            "clip_id": str(row["clip_id"]),
            "subject_id": str(row["subject_id"]),
            "fold_id": int(row["fold_id"]),
            "label": int(row["label"]),
            "window_index": int(row["window_index"]),
            "valid_frame_ratio": float(row["valid_frame_ratio"]),
            "mar_max": float(row["mar_max"]),
            "mar_p90": float(row["mar_p90"]),
            "ear_std": float(row["ear_std"]),
            "ear_mean": float(row["ear_mean"]),
        }
        for _, row in df_clean.loc[ext_mask].iterrows()
    ]

    # Phân tích độ đồng đều giữa 5 Official Folds
    fold_cols = ["ear_base", "perclos", "ear_mean", "avg_closure_duration_sec", "yawn_ratio", "pitch_drop_max"]
    fold_homogeneity: dict[str, dict[str, Any]] = {}
    for fid in sorted(df_clean["fold_id"].unique()):
        sub_f = df_clean[df_clean["fold_id"] == fid]
        sub_base_f = sub_f.groupby("subject_id")["ear_base"].first()
        stats_f: dict[str, Any] = {
            "n_rows": int(len(sub_f)),
            "n_subjects": int(sub_f["subject_id"].nunique()),
            "ear_base_subj_mean": float(sub_base_f.mean()),
            "ear_base_subj_std": float(sub_base_f.std(ddof=1)),
        }
        for col in fold_cols:
            stats_f[f"{col}_mean"] = float(sub_f[col].mean())
            stats_f[f"{col}_std"] = float(sub_f[col].std(ddof=1))
        fold_homogeneity[str(int(fid))] = stats_f

    # Single-Feature ROC-AUC cho 20 ML features + 6 raw metadata + 3 True Raw EAR khôi phục
    df_auc_src = pd.concat([df_clean, df_raw_ear], axis=1)
    auc_cols = (
        fe.FEATURE_COLUMNS
        + ["ear_base", "ear_mean_raw", "perclos_raw", "pitch_mean_raw", "yaw_mean_raw", "roll_mean_raw"]
        + ["ear_std_raw", "ear_min_raw", "ear_p10_raw"]
    )
    single_feature_auc: list[dict[str, Any]] = []
    for col in auc_cols:
        entry: dict[str, Any] = {"feature": col}
        for a, b, tag in [(0, 2, "0v2"), (0, 1, "0v1"), (1, 2, "1v2")]:
            sub = df_auc_src[df_auc_src["label"].isin([a, b])]
            y_bin = (sub["label"] == b).astype(int).to_numpy()
            auc_raw = float(roc_auc_score(y_bin, sub[col].to_numpy(dtype=np.float64)))
            entry[f"auc_{tag}_raw"] = auc_raw
            entry[f"auc_{tag}_sym"] = max(auc_raw, 1.0 - auc_raw)
        single_feature_auc.append(entry)
    single_feature_auc.sort(key=lambda r: r["auc_0v2_sym"], reverse=True)

    # Kiểm toán nhiễu danh tính khuôn mặt R2_subject vs R2_label trên 20 đặc trưng ML
    identity_variance: list[dict[str, Any]] = []
    for col in fe.FEATURE_COLUMNS:
        vals = df_clean[col].to_numpy(dtype=np.float64)
        r2_sub, r2_sub_adj = compute_eta_squared(vals, df_clean["subject_id"])
        r2_lbl, _ = compute_eta_squared(vals, df_clean["label"])
        identity_variance.append(
            {
                "feature": col,
                "r2_subject": r2_sub,
                "r2_subject_adj": r2_sub_adj,
                "r2_label": r2_lbl,
                "ratio_label_over_subject": float(r2_lbl / (r2_sub + 1e-9)),
            }
        )
    identity_variance.sort(key=lambda r: r["r2_subject"], reverse=True)

    # Phân vị 20 đặc trưng ML
    quantiles_out: dict[str, dict[str, float]] = {}
    q_df = df_clean[fe.FEATURE_COLUMNS].quantile([0.0, 0.01, 0.50, 0.99, 1.0])
    for col in fe.FEATURE_COLUMNS:
        quantiles_out[col] = {
            "min": float(q_df.loc[0.0, col]),
            "p01": float(q_df.loc[0.01, col]),
            "median": float(q_df.loc[0.50, col]),
            "p99": float(q_df.loc[0.99, col]),
            "max": float(q_df.loc[1.0, col]),
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": fe.SCHEMA_VERSION,
        "csv_columns": fe.CSV_COLUMNS,
        "min_valid_frame_ratio": float(min_valid_ratio),
        "source_files": source_files,
        "cleaning_summary": cleaning_stats,
        "integrity_checks": {
            "exact_33_columns": True,
            "nan_count": 0,
            "inf_count": 0,
            "duplicate_clip_window_count": 0,
            "subject_disjoint_across_folds": True,
            "min_valid_frame_ratio_observed": float(df_clean["valid_frame_ratio"].min()),
            "mean_valid_frame_ratio_observed": float(df_clean["valid_frame_ratio"].mean()),
            "true_raw_ear_reconstruction_max_abs_err": raw_ear_max_abs_err,
        },
        "coverage": {
            "n_rows": int(len(df_clean)),
            "n_subjects": int(df_clean["subject_id"].nunique()),
            "n_clips": int(df_clean["clip_id"].nunique()),
            "n_folds": int(df_clean["fold_id"].nunique()),
            "subjects_per_fold": {str(int(k)): int(v) for k, v in subjects_per_fold.items()},
            "fold_x_label_rows": {
                str(int(fid)): {str(int(lbl)): int(ct_rows.loc[fid, lbl]) for lbl in (0, 1, 2)}
                for fid in sorted(ct_rows.index)
            },
            "fold_x_label_subjects": {
                str(int(fid)): {str(int(lbl)): int(ct_subjs.loc[fid, lbl]) for lbl in (0, 1, 2)}
                for fid in sorted(ct_subjs.index)
            },
            "incomplete_or_missing_clips": incomplete_clips,
        },
        "ear_base_stats": ear_base_stats,
        "extreme_outliers_flagged": extreme_outliers,
        "fold_homogeneity": fold_homogeneity,
        "single_feature_roc_auc": single_feature_auc,
        "identity_vs_label_variance": identity_variance,
        "feature_quantiles": quantiles_out,
    }


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        description="Tổng hợp batch UTA-RLDD V2, áp Gatekeeper mù nhãn >=0.50 và kiểm toán Schema v2."
    )
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data" / "raw_batches")
    parser.add_argument("--output-csv", type=Path, default=PROJECT_ROOT / "data" / "dataset_features_cleaned.csv")
    parser.add_argument("--report-json", type=Path, default=PROJECT_ROOT / "data" / "dataset_audit_report.json")
    parser.add_argument("--min-valid-ratio", type=float, default=0.50)
    parser.add_argument("--pattern", type=str, default="*.csv")
    args = parser.parse_args(argv)

    df_raw, source_files = load_and_validate_batches(args.input_dir, pattern=args.pattern)
    df_clean, cleaning_stats = apply_blind_cleaning(df_raw, min_valid_ratio=args.min_valid_ratio)
    report = build_audit_report(
        df_clean=df_clean,
        cleaning_stats=cleaning_stats,
        source_files=source_files,
        min_valid_ratio=args.min_valid_ratio,
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(args.output_csv, index=False)
    args.report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    cov = report["coverage"]
    print("=" * 78)
    print(f"TỔNG HỢP & KIỂM TOÁN DỮ LIỆU SẠCH UTA-RLDD V2 (SCHEMA V{fe.SCHEMA_VERSION})")
    print("=" * 78)
    print(f"Nguồn batch        : {source_files}")
    print(f"Tổng dòng sạch     : {cov['n_rows']} / {cleaning_stats['raw_rows']} thô (33 cột chuẩn: True)")
    print(
        f"Bị loại (mù nhãn)  : NaN/Inf={cleaning_stats['dropped_nan_inf_rows']}, "
        f"Trùng={cleaning_stats['dropped_duplicate_rows']}, "
        f"valid<{args.min_valid_ratio:.2f}={cleaning_stats['dropped_low_valid_ratio_rows']}"
    )
    print(f"Độ phủ             : {cov['n_subjects']} subjects | {cov['n_clips']} clips | {cov['n_folds']} folds")
    print(
        f"True Raw EAR err   : {report['integrity_checks']['true_raw_ear_reconstruction_max_abs_err']:.2e}"
    )
    print(f"Clip thiếu (<30 w) : {len(cov['incomplete_or_missing_clips'])} clips")
    print(f"Ngoại lai gắn cờ   : {len(report['extreme_outliers_flagged'])} dòng (giữ nguyên cho Step 04)")
    print(
        "Top 3 R2_subject   : "
        + ", ".join(
            f"{r['feature']}={r['r2_subject']:.3f} (lbl={r['r2_label']:.4f})"
            for r in report["identity_vs_label_variance"][:3]
        )
    )
    print(f"Đã xuất CSV        : {args.output_csv}")
    print(f"Đã xuất Audit JSON : {args.report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
