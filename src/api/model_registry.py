"""
Quan ly suy luan stateless, metadata benchmark va trich xuat mau thuc te (samples) cho FastAPI.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.api.schemas import LABEL_MAP_EN, LABEL_MAP_VI
from src.app.model_loader import CausalTemporalModelEngine

FEATURE_UPPER_LIMITS: Dict[str, float] = {
    "ear_mean": 2.0,
    "ear_std": 2.0,
    "ear_min": 2.0,
    "ear_p10": 2.0,
    "perclos": 1.0,
    "blink_rate": 100.0,
    "avg_closure_duration_sec": 10.0,
    "eye_blink_mean": 1.0,
}

SAMPLE_KEY_MAP: Dict[int, str] = {
    0: "alert",
    1: "low_vigilant",
    2: "drowsy",
}


def predict_seq(engine: CausalTemporalModelEngine, seq_2d: np.ndarray) -> Dict[str, Any]:
    """
    Suy luan 1 buoc KHONG giu trang thai (stateless) tren ban sao nong cua engine.
    Dam bao thread-safe tuyet doi khi nhieu HTTP request goi dong thoi.
    """
    eng = copy.copy(engine)
    eng.reset_ema()
    warm = bool(seq_2d.shape[0] >= 3)
    pred = eng.predict_sequence(seq_2d, update_ema=True, is_warmed_up=warm)
    cls_id = int(pred.ml_class)
    probs = [float(x) for x in pred.probs.tolist()]
    raw_probs = [float(x) for x in pred.raw_probs.tolist()]

    return {
        "predicted_class": cls_id,
        "label_name": LABEL_MAP_EN[cls_id],
        "label_vi": LABEL_MAP_VI[cls_id],
        "risk_score": round(float(pred.risk_score), 6),
        "probabilities": {
            "focused_alert": round(probs[0], 6),
            "low_vigilant": round(probs[1], 6),
            "drowsy": round(probs[2], 6),
        },
        "raw_probabilities": [round(x, 6) for x in raw_probs],
        "raw_risk_score": round(float(pred.raw_risk_score), 6),
        "thresholds": [float(pred.thresholds[0]), float(pred.thresholds[1])],
        "history_len": int(pred.history_len),
        "is_warmed_up": bool(pred.is_warmed_up),
        "latency_ms": round(float(pred.infer_ms), 3),
        "model_version": pred.model_tag,
        "model_name": engine.model_name,
    }


def build_models_catalog(engines: Dict[str, CausalTemporalModelEngine]) -> Dict[str, Any]:
    """Tong hop thong tin kien truc, nguong va benchmark CV cua v2b & v2c cho GET /models."""
    catalog: Dict[str, Any] = {}
    for ver, eng in engines.items():
        meta = eng.meta
        oof = meta.get("unbiased_nested_oof", {})
        c_ema = oof.get("causal_ema", {})
        clip_m = oof.get("clip", {})
        metric_keys = ("Acc", "Macro_F1", "QWK", "Composite", "Severe_Err", "0v2_ROC_AUC")
        catalog[ver] = {
            "model_version": ver,
            "model_name": eng.model_name,
            "family": meta.get("family", ""),
            "ensemble_mode": eng.ensemble_mode,
            "formulation": eng.formulation,
            "ema_alpha": float(eng.ema_alpha),
            "thresholds": [float(eng.thresholds[0]), float(eng.thresholds[1])],
            "base_features": list(eng.temporal_config["base_features"]),
            "expanded_dim": len(eng.temporal_config.get("expanded_features", [])),
            "deque_maxlen": int(eng.temporal_config["deque_maxlen"]),
            "sample_cadence_sec": float(eng.temporal_config["sample_cadence_sec"]),
            "metrics": {
                "causal_ema": {k: round(float(c_ema[k]), 4) for k in metric_keys if k in c_ema},
                "clip": {k: round(float(clip_m[k]), 4) for k in metric_keys if k in clip_m},
            },
            "cpu_latency_ms": meta.get("cpu_latency_ms", {}),
        }
    return {"default_model": "v2b", "models": catalog}


def build_samples(engine_v2b: CausalTemporalModelEngine, csv_path: Path) -> Dict[str, Any]:
    """
    Trich xuat 3 mau thuc te tieu bieu (Alert, Low Vigilant, Drowsy) kem 11 cua so lich su
    va khoang gia tri thanh truot (feature_ranges) tu dataset_features_cleaned.csv.
    """
    base_features: List[str] = list(engine_v2b.temporal_config["base_features"])
    if not csv_path.exists():
        fallback_ranges = {
            f: {"min": 0.0, "max": FEATURE_UPPER_LIMITS.get(f, 1.0), "median": 0.2}
            for f in base_features
        }
        return {"base_features": base_features, "feature_ranges": fallback_ranges, "samples": {}}

    df = pd.read_csv(csv_path)

    feature_ranges: Dict[str, Dict[str, float]] = {}
    for feat in base_features:
        upper_cap = FEATURE_UPPER_LIMITS.get(feat, 10.0)
        raw_min = max(0.0, float(df[feat].min()))
        raw_max = min(upper_cap, max(raw_min + 1e-3, float(df[feat].max())))
        raw_med = float(np.clip(float(df[feat].median()), raw_min, raw_max))
        feature_ranges[feat] = {
            "min": round(raw_min, 4),
            "max": round(raw_max, 4),
            "median": round(raw_med, 4),
        }

    prob_keys = {0: "focused_alert", 1: "low_vigilant", 2: "drowsy"}
    best_by_label: Dict[int, tuple[tuple[int, int, float], Dict[str, Any]]] = {}

    for clip_id, grp in df.groupby("clip_id", sort=False):
        if len(grp) < 12:
            continue
        grp_sorted = grp.sort_values("window_index").tail(12)
        true_lbl = int(grp_sorted["label"].iloc[-1])
        if true_lbl not in (0, 1, 2):
            continue

        seq_2d = grp_sorted[base_features].to_numpy(dtype=np.float64)
        pred_full = predict_seq(engine_v2b, seq_2d)
        pred_single = predict_seq(engine_v2b, seq_2d[-1:, :])

        prob_correct = float(pred_full["probabilities"][prob_keys[true_lbl]])
        rank_key = (
            1 if pred_full["predicted_class"] == true_lbl else 0,
            1 if pred_single["predicted_class"] == true_lbl else 0,
            prob_correct,
        )

        prev = best_by_label.get(true_lbl)
        if prev is None or rank_key > prev[0]:
            rows_dicts = [
                {
                    col: round(
                        float(
                            np.clip(
                                float(row[col]),
                                feature_ranges[col]["min"],
                                feature_ranges[col]["max"],
                            )
                        ),
                        6,
                    )
                    for col in base_features
                }
                for _, row in grp_sorted.iterrows()
            ]
            last_row = grp_sorted.iloc[-1]
            entry = {
                "key": SAMPLE_KEY_MAP[true_lbl],
                "true_label": true_lbl,
                "label_name": LABEL_MAP_EN[true_lbl],
                "label_vi": LABEL_MAP_VI[true_lbl],
                "clip_id": str(clip_id),
                "subject_id": str(last_row["subject_id"]),
                "window_index": int(last_row["window_index"]),
                "sample": rows_dicts[-1],
                "history": rows_dicts[:-1],
                "selection_note": (
                    f"Mẫu thực tế từ {clip_id} (cửa sổ #{int(last_row['window_index'])}, "
                    f"P(lớp đúng)={prob_correct:.1%} với 12 cửa sổ nhân quả)."
                ),
            }
            best_by_label[true_lbl] = (rank_key, entry)

    samples_out = {
        SAMPLE_KEY_MAP[lbl]: best_by_label[lbl][1]
        for lbl in (0, 1, 2)
        if lbl in best_by_label
    }
    return {
        "base_features": base_features,
        "feature_ranges": feature_ranges,
        "samples": samples_out,
    }
