"""Option 2 Multi-Model Framework: Score-Level Weighted Ensemble and Feature-Level Fusion."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image
from scipy.optimize import minimize

from pipeline.utils import extract_hog_lbp, load_json


def optimize_ensemble_weights_oof(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    l2_uniform_reg: float = 0.02,
) -> np.ndarray:
    """Optimize simplex ensemble weights strictly on OOF validation probabilities (zero test leakage).

    Minimizes binary cross-entropy plus a gentle L2 pull toward uniform weights [1/M, ..., 1/M]
    so no single validation fold dominates the ensemble.
    """
    n_models = oof_probs.shape[1]
    w0 = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    eps = 1e-6

    def objective(w: np.ndarray) -> float:
        p = np.clip(oof_probs @ w, eps, 1.0 - eps)
        bce = -np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))
        reg = l2_uniform_reg * float(np.sum((w - w0) ** 2))
        return float(bce + reg)

    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    bounds = [(0.0, 1.0) for _ in range(n_models)]
    res = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    if not res.success:
        return w0
    w_opt = np.clip(res.x, 0.0, 1.0)
    return w_opt / np.sum(w_opt)


class Option2FusionManager:
    """Runs both Option 2 workflows: Score-Level Ensemble and Handcrafted + Deep Feature Fusion."""

    def __init__(self, config: dict[str, Any], base_dir: Path) -> None:
        self.config = config
        self.base_dir = base_dir
        self.weights_dir = base_dir / config["paths"]["weights_dir"]
        self.class_names = config["classes"]["binary"]

        ens_path = self.weights_dir / config["option2"]["ensemble_config_file"]
        self.ensemble_cfg = load_json(ens_path) if ens_path.exists() else {}

        fusion_path = self.weights_dir / config["option2"]["feature_fusion_file"]
        self.feature_fusion_bundle = joblib.load(fusion_path) if fusion_path.exists() else None

    def get_status(self) -> dict[str, str]:
        return {
            "score_ensemble": "loaded" if self.ensemble_cfg else "default_uniform",
            "feature_fusion": "loaded" if self.feature_fusion_bundle is not None else "missing_weights",
        }

    def predict_score_ensemble(self, a2_probs: dict[str, float]) -> dict[str, Any]:
        """Compute unweighted average and validation-weighted ensemble predictions."""
        t0 = time.perf_counter()
        keys = ["efficientnet_b0", "densenet121", "resnet50", "mobilenet_v2"]
        available = [k for k in keys if k in a2_probs]
        if not available:
            return {"status": "unavailable", "label": "N/A", "confidence": 0.0, "prob_diseased": 0.0}

        raw_weights = self.ensemble_cfg.get("weights", {k: 0.25 for k in keys})
        weights = np.array([float(raw_weights.get(k, 0.25)) for k in available], dtype=np.float64)
        if weights.sum() <= 0:
            weights = np.full(len(available), 1.0 / len(available))
        else:
            weights = weights / weights.sum()

        probs_vec = np.array([a2_probs[k] for k in available], dtype=np.float64)
        prob_weighted = float(np.dot(weights, probs_vec))
        prob_unweighted = float(np.mean(probs_vec))

        pred_idx = int(prob_weighted >= 0.5)
        conf = prob_weighted if pred_idx == 1 else (1.0 - prob_weighted)
        votes_diseased = int(np.sum(probs_vec >= 0.5))
        dt_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "status": "ok",
            "label": self.class_names[pred_idx],
            "prob_diseased": prob_weighted,
            "confidence": float(conf),
            "unweighted_prob_diseased": prob_unweighted,
            "unweighted_label": self.class_names[int(prob_unweighted >= 0.5)],
            "weights_used": {k: float(w) for k, w in zip(available, weights)},
            "agreement": f"{max(votes_diseased, len(available) - votes_diseased)}/{len(available)} models agree",
            "inference_ms": dt_ms,
        }

    def predict_feature_fusion(
        self,
        pil_img: Image.Image,
        deep_embeddings: dict[str, np.ndarray],
    ) -> dict[str, Any]:
        """Fuse A1 handcrafted (HOG + LBP) features with A2 deep CNN embeddings."""
        if self.feature_fusion_bundle is None:
            return {"status": "missing_weights", "label": "N/A", "confidence": 0.0, "prob_diseased": 0.0}

        t0 = time.perf_counter()
        hc_vec = extract_hog_lbp(pil_img).reshape(1, -1)

        order = self.feature_fusion_bundle["deep_model_order"]
        deep_parts = []
        for k in order:
            if k not in deep_embeddings:
                return {"status": "missing_embedding", "label": "N/A", "confidence": 0.0, "prob_diseased": 0.0}
            v = deep_embeddings[k].astype(np.float64)
            norm = np.linalg.norm(v)
            if norm > 0:
                v = v / norm
            deep_parts.append(v)
        deep_vec = np.concatenate(deep_parts, axis=0).reshape(1, -1)

        hc_z = self.feature_fusion_bundle["hc_pca"].transform(
            self.feature_fusion_bundle["hc_scaler"].transform(hc_vec)
        )
        deep_z = self.feature_fusion_bundle["deep_pca"].transform(
            self.feature_fusion_bundle["deep_scaler"].transform(deep_vec)
        )
        fused = np.concatenate([hc_z, deep_z], axis=1)
        probs = self.feature_fusion_bundle["meta_clf"].predict_proba(fused)[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0

        prob_diseased = float(probs[1])
        pred_idx = int(prob_diseased >= 0.5)
        conf = float(probs[pred_idx])

        return {
            "status": "ok",
            "label": self.class_names[pred_idx],
            "prob_diseased": prob_diseased,
            "confidence": conf,
            "handcrafted_raw_dims": int(hc_vec.shape[1]),
            "deep_raw_dims": int(deep_vec.shape[1]),
            "fused_pca_dims": int(fused.shape[1]),
            "inference_ms": dt_ms,
        }
