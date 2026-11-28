"""
Bo nap mo hinh & quan ly chuoi lich su nhan qua cho Phase 5 (Zero Train-Serve Skew).

Ho tro song song ca 2 goi model CT-08-Long k=(3,6,12) (d=112):
- models/models_v2b (Mac dinh): CatBoost_multiclass_ct (5-fold soft-voting, EMA alpha=0.55 tren [P0, P1, P2]).
- models/models_v2c (Tuy chon): Heterogeneous_CatBoost_LGBM_CNN1D_ct (5-fold simplex blend + Folded-BN Pure-NumPy 1D-CNN,
  EMA alpha=0.45 tren mean_risk S in [0, 2], cat nguong [0.725, 1.265]).
"""

from __future__ import annotations

import os

# Khoa don luong OpenMP/BLAS truoc khi import numpy/sklearn/catboost/lightgbm de tranh nghen CPU tren Windows.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import joblib
import numpy as np
from sklearn.exceptions import InconsistentVersionWarning

from src.core.feature_extractor import (
    DEFAULT_THRESHOLDS,
    EAR_BASE_CLIP_MAX,
    EAR_BASE_CLIP_MIN,
    REF_EAR,
    SCHEMA_VERSION,
    WindowFeatures,
)

_GELU_SQRT_2_OVER_PI: float = float(np.sqrt(2.0 / np.pi))


def compute_causal_temporal_vector_from_seq(seq_2d: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    """
    Tao vector dac trung Causal Temporal (CT-08-Long, d=112) tu chuoi (L, d_base).
    Khop tuyet doi (< 1e-12) voi pipeline huan luyen Step 04b/04c (std_ddof=0, min_periods=1, 0 expanding).
    """
    seq = np.asarray(seq_2d, dtype=np.float64)
    if seq.ndim != 2 or seq.shape[0] < 1:
        raise ValueError(f"Ky vong seq_2d 2 chieu khong rong, nhan shape={seq.shape}")

    base_features = cfg["base_features"]
    d_base = len(base_features)
    if seq.shape[1] < d_base:
        raise ValueError(f"So chieu dau vao {seq.shape[1]} < d_base={d_base}")

    if not cfg.get("enabled", False):
        return np.nan_to_num(seq[-1, :d_base].copy(), nan=0.0, posinf=0.0, neginf=0.0)

    out = np.empty(len(cfg["expanded_features"]), dtype=np.float64)
    out[:d_base] = seq[-1, :d_base]
    pos = d_base
    means_by_k: Dict[int, np.ndarray] = {}
    ddof = int(cfg.get("std_ddof", 0))

    for k in cfg["rolling_ks"]:
        win = seq[-int(k) :, :d_base]
        m = win.mean(axis=0)
        means_by_k[int(k)] = m
        out[pos : pos + d_base] = m
        pos += d_base
        out[pos : pos + d_base] = win.std(axis=0, ddof=ddof)
        pos += d_base
        out[pos : pos + d_base] = win.max(axis=0)
        pos += d_base
        out[pos : pos + d_base] = win.min(axis=0)
        pos += d_base

    for ks_s, ks_l in cfg.get("drift_pairs", []):
        out[pos : pos + d_base] = means_by_k[int(ks_s)] - means_by_k[int(ks_l)]
        pos += d_base

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def pad_seq_left_replicate(seq_raw: np.ndarray, target_len: int = 12) -> np.ndarray:
    """Lap buoc dau x[0] neu chuoi < target_len (khop 100% luc train Pure-NumPy 1D-CNN Step 04c)."""
    arr = np.asarray(seq_raw, dtype=np.float64)
    if len(arr) >= target_len:
        return arr[-target_len:]
    pad = np.repeat(arr[0:1], target_len - len(arr), axis=0)
    return np.concatenate([pad, arr], axis=0)


def _numpy_gelu_tanh(x: np.ndarray) -> np.ndarray:
    """Khop chinh xac nn.GELU(approximate='tanh') cua PyTorch bang NumPy thuan."""
    return 0.5 * x * (1.0 + np.tanh(_GELU_SQRT_2_OVER_PI * (x + 0.044715 * (x * x * x))))


def _causal_conv1d_k3_numpy(x_btc: np.ndarray, w_fold: np.ndarray, b_fold: np.ndarray) -> np.ndarray:
    """Tinh Conv1d kernel=3 causal left-pad bang dung 3 phep nhan ma tran sieu nhe."""
    bsz, t_steps, c_in = x_btc.shape
    x_pad = np.zeros((bsz, t_steps + 2, c_in), dtype=np.float64)
    x_pad[:, 2:, :] = x_btc
    return (
        x_pad[:, 0:t_steps, :] @ w_fold[:, :, 0].T
        + x_pad[:, 1 : t_steps + 1, :] @ w_fold[:, :, 1].T
        + x_pad[:, 2 : t_steps + 2, :] @ w_fold[:, :, 2].T
        + b_fold[None, None, :]
    )


def predict_cnn_numpy_batch(cnn_np: Dict[str, Any], seq_btc: np.ndarray) -> np.ndarray:
    """Suy luan Causal_1D_CNN (Folded-BN) thuan NumPy: tra ve S = P(y>=1) + P(y=2) trong [0, 2]."""
    arr = np.asarray(seq_btc, dtype=np.float64)
    x = (np.clip(arr, cnn_np["winsor_lo"], cnn_np["winsor_hi"]) - cnn_np["scaler_center"]) / cnn_np["scaler_scale"]
    h = _numpy_gelu_tanh(_causal_conv1d_k3_numpy(x, cnn_np["conv1_w"], cnn_np["conv1_b"]))
    h = _numpy_gelu_tanh(_causal_conv1d_k3_numpy(h, cnn_np["conv2_w"], cnn_np["conv2_b"]))
    feat = np.concatenate([h[:, -1, :], h.mean(axis=1)], axis=1)
    logits = feat @ cnn_np["head_w"].T + cnn_np["head_b"]
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    return np.clip(probs[:, 0], 0.0, 1.0) + np.clip(probs[:, 1], 0.0, 1.0)


def _force_single_thread_estimator(est: Any) -> Any:
    """Ep cac estimator cay quyet dinh ve 1 luong de suy luan don dong dat do tre thap nhat."""
    if hasattr(est, "get_params") and hasattr(est, "set_params"):
        params = est.get_params(deep=False)
        for key in ("n_jobs", "thread_count", "nthread"):
            if key in params:
                try:
                    est.set_params(**{key: 1})
                except Exception:
                    pass
    return est


def _predict_proba_single_thread(est: Any, X: np.ndarray) -> np.ndarray:
    """Goi predict_proba don luong an toan cho CatBoost, LightGBM va sklearn."""
    if est.__class__.__name__ == "CatBoostClassifier":
        return np.asarray(est.predict_proba(X, thread_count=1), dtype=np.float64)
    return np.asarray(est.predict_proba(X), dtype=np.float64)


def _risk_to_display_probs(risk_s: float) -> np.ndarray:
    """Quy doi diem rui ro lien tuc S in [0, 2] sang vector xac suat hien thi [p0, p1, p2]."""
    s = float(np.clip(risk_s, 0.0, 2.0))
    p2 = float(np.clip(s - 1.0, 0.0, 1.0)) if s > 1.0 else 0.0
    p0 = float(np.clip(1.0 - s, 0.0, 1.0)) if s < 1.0 else 0.0
    p1 = max(0.0, 1.0 - p0 - p2)
    return np.array([p0, p1, p2], dtype=np.float64)


class CausalHistoryManager:
    """
    Quan ly hang doi lich su nhan qua deque(maxlen=12) theo dung chu ky sample_cadence_sec = 20.0s.

    Tranh Train-Serve Skew khi app suy luan moi 0.5s:
    - anchor_deque chi chot 1 cua so chuan moi 20.0 giay (ke tu khi cua so 10s dau tien hoan tat).
    - Giua cac moc 20s, neu cua so hien tai con chong lan (< 10s ke tu anchor cuoi) thi thay the
      phan tu cuoi; neu da tach roi (>= 10s) thi ghep [toi da 11 anchor qua khu, x_curr].
    """

    def __init__(self, temporal_config: Dict[str, Any], window_size_sec: float = 10.0) -> None:
        self.base_features: List[str] = list(temporal_config["base_features"])
        self.deque_maxlen: int = int(temporal_config.get("deque_maxlen", 12))
        self.sample_cadence_sec: float = float(temporal_config.get("sample_cadence_sec", 20.0))
        self.window_size_sec: float = float(window_size_sec)
        self._anchors: deque[Tuple[float, np.ndarray]] = deque(maxlen=self.deque_maxlen)

    def reset(self) -> None:
        """Xoa toan bo lich su da tich luy trong phien."""
        self._anchors.clear()

    @property
    def anchor_count(self) -> int:
        return len(self._anchors)

    @property
    def last_anchor_ts(self) -> Optional[float]:
        return self._anchors[-1][0] if self._anchors else None

    def extract_base_vector(self, win_feat: WindowFeatures) -> np.ndarray:
        """Rut trich dung vector 8 chieu (FS-08) tu WindowFeatures theo thu tu base_features."""
        data = win_feat.to_dict()
        vec = np.array([float(data[col]) for col in self.base_features], dtype=np.float64)
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    def next_anchor_countdown_sec(self, now_ts_sec: float, session_elapsed_sec: float) -> float:
        """Thoi gian con lai (giay) toi lan chot moc 20s ke tiep."""
        if not self._anchors:
            return float(max(0.0, self.window_size_sec - session_elapsed_sec))
        elapsed_since = max(0.0, now_ts_sec - self._anchors[-1][0])
        return float(max(0.0, self.sample_cadence_sec - elapsed_since))

    def step_live(
        self,
        x_curr_1d: np.ndarray,
        now_ts_sec: float,
        session_elapsed_sec: float,
        valid_window: bool = True,
    ) -> Tuple[np.ndarray, int, float]:
        """
        Cap nhat lich su (neu du dieu kien moc 20s & valid_window) va tra ve:
            (seq_2d co shape (L, d_base), do dai L trong [1, 12], countdown toi moc tiep theo).
        """
        x_c = np.asarray(x_curr_1d, dtype=np.float64).reshape(-1).copy()
        if valid_window:
            if not self._anchors:
                if session_elapsed_sec >= self.window_size_sec - 1e-6:
                    self._anchors.append((float(now_ts_sec), x_c))
            else:
                if (now_ts_sec - self._anchors[-1][0]) >= self.sample_cadence_sec - 1e-6:
                    self._anchors.append((float(now_ts_sec), x_c))

        if not self._anchors:
            seq_2d = x_c[None, :]
        else:
            dt_since = now_ts_sec - self._anchors[-1][0]
            if dt_since < self.window_size_sec - 1e-6:
                hist = [vec for _, vec in list(self._anchors)[:-1]]
            else:
                hist = [vec for _, vec in list(self._anchors)[-(self.deque_maxlen - 1) :]]
            seq_2d = np.vstack(hist + [x_c]) if hist else x_c[None, :]

        countdown = self.next_anchor_countdown_sec(now_ts_sec, session_elapsed_sec)
        return seq_2d, int(seq_2d.shape[0]), countdown

    def push_discrete_window(self, x_base_1d: np.ndarray, ts_sec: float = 0.0) -> np.ndarray:
        """Day truc tiep 1 cua so roi rac vao anchor_deque (dung cho replay offline CSV)."""
        x_c = np.asarray(x_base_1d, dtype=np.float64).reshape(-1).copy()
        self._anchors.append((float(ts_sec), x_c))
        return np.vstack([vec for _, vec in self._anchors])


@dataclass
class ModelPrediction:
    """Ket qua suy luan ML cho 1 nhip cap nhat (0.5-1.0s)."""

    ml_class: int
    probs: np.ndarray
    raw_probs: np.ndarray
    risk_score: float
    raw_risk_score: float
    thresholds: Tuple[float, float]
    infer_ms: float
    history_len: int
    history_maxlen: int
    is_warmed_up: bool
    model_tag: str


class CausalTemporalModelEngine:
    """
    Bo suy luan linh hoat cho Phase 5: nap chuan xac ca models_v2b lan models_v2c,
    kiem dinh hop dong Schema v2 va tinh EMA dung theo tung loai mo hinh.
    """

    def __init__(self, model_dir: Path | str, ema_alpha_override: Optional[float] = None) -> None:
        self._ema_alpha_override = ema_alpha_override
        self._load_artifacts(Path(model_dir))

    def _load_artifacts(self, model_dir: Path) -> None:
        if not model_dir.exists():
            raise FileNotFoundError(f"Khong tim thay thu muc model: {model_dir}")
        meta_path = model_dir / "feature_metadata.json"
        bundle_path = model_dir / "best_model.joblib"
        if not meta_path.exists() or not bundle_path.exists():
            raise FileNotFoundError(f"Thieu feature_metadata.json hoac best_model.joblib trong {model_dir}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self._validate_schema(meta)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
            bundle = joblib.load(bundle_path)

        if bundle.get("temporal_config") != meta.get("temporal_config"):
            raise ValueError(f"temporal_config giua best_model.joblib va feature_metadata.json khong khop tai {model_dir}")

        self._force_single_thread_bundle(bundle)

        self.model_dir: Path = model_dir
        self.meta: Dict[str, Any] = meta
        self.bundle: Dict[str, Any] = bundle
        self.temporal_config: Dict[str, Any] = dict(meta["temporal_config"])
        self.ensemble_mode: str = str(bundle.get("ensemble_mode", meta.get("ensemble_mode", "5fold_soft_voting")))
        self.formulation: str = str(bundle.get("formulation", meta.get("formulation", "multiclass")))
        self.model_name: str = str(bundle.get("model_name", meta.get("model_name", model_dir.name)))
        self.model_tag: str = "v2c" if self.ensemble_mode == "5fold_heterogeneous_soft_voting" else "v2b"

        rec_alpha = float(meta.get("ema_alpha_recommended", 0.55 if self.model_tag == "v2b" else 0.45))
        self.ema_alpha: float = float(self._ema_alpha_override) if self._ema_alpha_override is not None else rec_alpha

        raw_thresh = bundle.get("ordinal_thresholds") or meta.get("ordinal_thresholds")
        if raw_thresh is not None and len(raw_thresh) == 2:
            self.thresholds: Tuple[float, float] = (float(raw_thresh[0]), float(raw_thresh[1]))
        else:
            # Vach tham chieu cho multiclass argmax tren thang S in [0, 2]
            self.thresholds = (0.67, 1.33)

        self.reset_ema()

    @staticmethod
    def _validate_schema(meta: Dict[str, Any]) -> None:
        if meta.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Lech schema_version: {meta.get('schema_version')} != {SCHEMA_VERSION}")
        if not np.isclose(float(meta.get("ref_ear", -1.0)), REF_EAR, atol=1e-6):
            raise ValueError(f"Lech ref_ear: {meta.get('ref_ear')} != {REF_EAR}")
        ear_clip = meta.get("ear_base_clip", [])
        if len(ear_clip) != 2 or not (
            np.isclose(ear_clip[0], EAR_BASE_CLIP_MIN, atol=1e-6)
            and np.isclose(ear_clip[1], EAR_BASE_CLIP_MAX, atol=1e-6)
        ):
            raise ValueError(f"Lech ear_base_clip: {ear_clip} != [{EAR_BASE_CLIP_MIN}, {EAR_BASE_CLIP_MAX}]")
        th_meta = meta.get("default_thresholds", {})
        for key, expected_val in DEFAULT_THRESHOLDS.items():
            if key not in th_meta or not np.isclose(float(th_meta[key]), float(expected_val), atol=1e-6):
                raise ValueError(f"Lech default_thresholds[{key}]: {th_meta.get(key)} != {expected_val}")
        tcfg = meta.get("temporal_config", {})
        if not tcfg.get("enabled", False) or int(tcfg.get("std_ddof", -1)) != 0 or int(tcfg.get("min_periods", -1)) != 1:
            raise ValueError(f"temporal_config khong hop le cho Phase 5: {tcfg}")

    @staticmethod
    def _force_single_thread_bundle(bundle: Dict[str, Any]) -> None:
        for f_item in bundle.get("folds", []):
            if "branch_artifacts" in f_item:
                for b_name, b_art in f_item["branch_artifacts"].items():
                    if b_name != "cnn_numpy" and isinstance(b_art, dict):
                        for est_key in ("estimator", "estimator_ge1", "estimator_eq2"):
                            if est_key in b_art:
                                _force_single_thread_estimator(b_art[est_key])
            else:
                for est_key in ("estimator", "estimator_ge1", "estimator_eq2"):
                    if est_key in f_item:
                        _force_single_thread_estimator(f_item[est_key])

    def reset_ema(self) -> None:
        """Reset trang thai bo loc EMA (giu nguyen lich su deque khi hot-swap model)."""
        self._ema_probs: Optional[np.ndarray] = None
        self._ema_risk: Optional[float] = None
        self._last_pred: Optional[ModelPrediction] = None

    def hot_swap_model(self, new_model_dir: Path | str, ema_alpha_override: Optional[float] = None) -> None:
        """Doi nong giua models_v2b <-> models_v2c ma khong xoa lich su deque(maxlen=12)."""
        self._ema_alpha_override = ema_alpha_override
        self._load_artifacts(Path(new_model_dir))

    def _infer_raw(self, seq_2d: np.ndarray) -> Tuple[np.ndarray, float]:
        tcfg = self.temporal_config
        x_ct = compute_causal_temporal_vector_from_seq(seq_2d, tcfg).reshape(1, -1)
        folds_list = self.bundle["folds"]
        n_folds = float(len(folds_list))

        if self.ensemble_mode == "5fold_heterogeneous_soft_voting":
            seq_btc = pad_seq_left_replicate(seq_2d, target_len=int(tcfg["deque_maxlen"]))[None, :, :]
            weights = self.bundle["blend_weights"]
            branches = self.bundle["branches"]
            b_forms = self.bundle["branch_formulations"]
            risk_sum = 0.0

            for f_item in folds_list:
                s_fold = 0.0
                for b_idx, b_name in enumerate(branches):
                    w_b = float(weights[b_idx])
                    if w_b <= 0.0:
                        continue
                    b_art = f_item["branch_artifacts"][b_name]
                    if b_name == "cnn_numpy":
                        s_b = float(predict_cnn_numpy_batch(b_art, seq_btc)[0])
                    else:
                        x_use = x_ct
                        if b_art.get("winsor_lo") is not None:
                            x_use = np.clip(x_use, b_art["winsor_lo"], b_art["winsor_hi"])
                        if b_art.get("scaler") is not None:
                            x_use = b_art["scaler"].transform(x_use)
                        if b_forms[b_name] == "multiclass":
                            p3 = _predict_proba_single_thread(b_art["estimator"], x_use)[0]
                            s_b = float(np.clip(p3[1] + 2.0 * p3[2], 0.0, 2.0))
                        else:
                            p_ge1 = float(_predict_proba_single_thread(b_art["estimator_ge1"], x_use)[0, 1])
                            p_eq2 = float(_predict_proba_single_thread(b_art["estimator_eq2"], x_use)[0, 1])
                            s_b = float(np.clip(p_ge1, 0.0, 1.0) + np.clip(p_eq2, 0.0, 1.0))
                    s_fold += w_b * s_b
                risk_sum += s_fold

            raw_risk = float(np.clip(risk_sum / n_folds, 0.0, 2.0))
            return _risk_to_display_probs(raw_risk), raw_risk

        p3_sum = np.zeros(3, dtype=np.float64)
        risk_sum = 0.0
        for f_item in folds_list:
            x_use = x_ct
            if f_item.get("winsor_lo") is not None:
                x_use = np.clip(x_use, f_item["winsor_lo"], f_item["winsor_hi"])
            if f_item.get("scaler") is not None:
                x_use = f_item["scaler"].transform(x_use)
            if self.formulation == "multiclass":
                p3 = _predict_proba_single_thread(f_item["estimator"], x_use)[0]
                p3_sum += p3
                risk_sum += float(np.clip(p3[1] + 2.0 * p3[2], 0.0, 2.0))
            else:
                p_ge1 = float(_predict_proba_single_thread(f_item["estimator_ge1"], x_use)[0, 1])
                p_eq2 = float(_predict_proba_single_thread(f_item["estimator_eq2"], x_use)[0, 1])
                p0 = max(0.0, min(1.0, 1.0 - p_ge1))
                p2 = max(0.0, min(1.0, p_eq2))
                p1 = max(0.0, p_ge1 - p2)
                tot = p0 + p1 + p2
                p3_sum += np.array([p0, p1, p2], dtype=np.float64) / (tot if tot > 1e-12 else 1.0)
                risk_sum += float(np.clip(p_ge1, 0.0, 1.0) + np.clip(p_eq2, 0.0, 1.0))

        raw_probs = p3_sum / n_folds
        raw_probs = raw_probs / max(float(raw_probs.sum()), 1e-12)
        raw_risk = float(np.clip(risk_sum / n_folds, 0.0, 2.0))
        return raw_probs, raw_risk

    def finalize_prediction(
        self,
        raw_probs: np.ndarray,
        raw_risk: float,
        history_len: int,
        update_ema: bool = True,
        is_warmed_up: Optional[bool] = None,
        infer_ms: float = 0.0,
    ) -> ModelPrediction:
        """
        Ap dung bo loc EMA chuan theo tung loai model (v2b/v2c) tu (raw_probs, raw_risk)
        va tra ve ModelPrediction (dung chung cho ca local inference va API client).
        """
        raw_p = np.asarray(raw_probs, dtype=np.float64).reshape(-1)
        raw_r = float(raw_risk)
        hist_len = int(history_len)
        hist_maxlen = int(self.temporal_config["deque_maxlen"])
        warm_flag = bool(hist_len >= 3) if is_warmed_up is None else bool(is_warmed_up)

        if self.model_tag == "v2b" and self.formulation == "multiclass":
            # Step 04b: EMA truc tiep tren vector xac suat [P0, P1, P2] (alpha = 0.55)
            if update_ema or self._ema_probs is None:
                if self._ema_probs is None:
                    self._ema_probs = raw_p.copy()
                else:
                    self._ema_probs = self.ema_alpha * raw_p + (1.0 - self.ema_alpha) * self._ema_probs
                self._ema_probs = self._ema_probs / max(float(self._ema_probs.sum()), 1e-12)
            probs_out = self._ema_probs.copy()
            risk_out = float(np.clip(probs_out[1] + 2.0 * probs_out[2], 0.0, 2.0))
            ml_cls = int(np.argmax(probs_out))
        else:
            # Step 04c (hoac ordinal_2stage): EMA truc tiep tren mean_risk S (alpha = 0.45) roi cat nguong
            if update_ema or self._ema_risk is None:
                if self._ema_risk is None:
                    self._ema_risk = float(raw_r)
                else:
                    self._ema_risk = float(self.ema_alpha * raw_r + (1.0 - self.ema_alpha) * self._ema_risk)
            risk_out = float(np.clip(self._ema_risk, 0.0, 2.0))
            t1, t2 = self.thresholds
            ml_cls = 2 if risk_out >= t2 else (1 if risk_out >= t1 else 0)
            probs_out = _risk_to_display_probs(risk_out)

        pred = ModelPrediction(
            ml_class=ml_cls,
            probs=probs_out,
            raw_probs=raw_p,
            risk_score=risk_out,
            raw_risk_score=raw_r,
            thresholds=self.thresholds,
            infer_ms=float(infer_ms),
            history_len=hist_len,
            history_maxlen=hist_maxlen,
            is_warmed_up=warm_flag,
            model_tag=self.model_tag,
        )
        self._last_pred = pred
        return pred

    def predict_sequence(
        self,
        seq_2d: np.ndarray,
        update_ema: bool = True,
        is_warmed_up: Optional[bool] = None,
    ) -> ModelPrediction:
        """
        Suy luan mot buoc tu chuoi seq_2d (L, 8) va cap nhat bo loc EMA chuan theo tung loai model.
        """
        t0 = time.perf_counter()
        raw_probs, raw_risk = self._infer_raw(seq_2d)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return self.finalize_prediction(
            raw_probs=raw_probs,
            raw_risk=raw_risk,
            history_len=int(seq_2d.shape[0]),
            update_ema=update_ema,
            is_warmed_up=is_warmed_up,
            infer_ms=infer_ms,
        )

    def hold_last(self, history_len: int = 1, is_warmed_up: bool = False) -> Optional[ModelPrediction]:
        """Dong bang ket qua ML gan nhat khi Gatekeeper (valid_frame_ratio < 0.50) khong dat."""
        if self._last_pred is None:
            return None
        return ModelPrediction(
            ml_class=self._last_pred.ml_class,
            probs=self._last_pred.probs.copy(),
            raw_probs=self._last_pred.raw_probs.copy(),
            risk_score=self._last_pred.risk_score,
            raw_risk_score=self._last_pred.raw_risk_score,
            thresholds=self.thresholds,
            infer_ms=0.0,
            history_len=history_len,
            history_maxlen=int(self.temporal_config["deque_maxlen"]),
            is_warmed_up=is_warmed_up,
            model_tag=self.model_tag,
        )
