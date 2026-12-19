"""Unified PlantCare AI pipeline exposing the single analyze(image) entry point."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pipeline.classify import ClassificationManager
from pipeline.detect import DetectionManager
from pipeline.fusion import Option2FusionManager
from pipeline.gradcam import generate_gradcam, generate_side_by_side_gradcam
from pipeline.segment import SegmentationManager
from pipeline.utils import limit_image_size, load_config, open_image_bounded


class PlantCarePipeline:
    """Loads all models once and runs Bonus LeafGate-EfficientNet, A1/A2 classification,
    Option 2 fusion, side-by-side Grad-CAM, PlantSeg detection, and lesion segmentation.
    """

    def __init__(self, config_path: str | Path | None = None) -> None:
        if config_path is None:
            self.base_dir = Path(__file__).resolve().parent.parent
            cfg_file = self.base_dir / "config.yaml"
        else:
            cfg_file = Path(config_path).resolve()
            self.base_dir = cfg_file.parent

        self.config = load_config(cfg_file)
        self.classifier = ClassificationManager(self.config, self.base_dir)
        self.fusion = Option2FusionManager(self.config, self.base_dir)
        self.detector = DetectionManager(self.config, self.base_dir)
        self.segmenter = SegmentationManager(self.config, self.base_dir)

    def get_weight_status(self) -> dict[str, dict[str, str]]:
        """Report exact active checkpoint status for every module (zero hidden fallbacks)."""
        return {
            "bonus_option1_leafgate": {
                "leafgate_efficientnet": self.classifier.leafgate_status,
                "vanilla_ablation_baseline": self.classifier.vanilla_ablation_status,
            },
            "a2_classifiers": dict(self.classifier.a2_status),
            "a1_cnns": dict(self.classifier.a1_cnn_status),
            "a1_classical": dict(self.classifier.a1_classical_status),
            "option2_fusion": self.fusion.get_status(),
            "detectors": dict(self.detector.status),
            "segmenters": dict(self.segmenter.status),
        }

    def analyze(
        self,
        image: Image.Image | np.ndarray | str | Path,
        tasks: list[str] | None = None,
        cls_models: list[str] | None = None,
        det_models: list[str] | None = None,
        seg_models: list[str] | None = None,
        gradcam_model: str = "efficientnet_b0",
        conf_threshold: float | None = None,
        mask_threshold: float | None = None,
        allow_preview_fallback: bool = True,
    ) -> dict[str, Any]:
        """Single entry point returning predictions, Bonus LeafGate, Option 2, overlays, and timing."""
        t_start = time.perf_counter()

        if isinstance(image, (str, Path)):
            pil_img = open_image_bounded(image, 1024)
        elif isinstance(image, np.ndarray):
            pil_img = limit_image_size(Image.fromarray(image).convert("RGB"), 1024)
        elif isinstance(image, Image.Image):
            pil_img = limit_image_size(image.convert("RGB"), 1024)
        else:
            raise TypeError("image must be a PIL.Image, numpy.ndarray, or file path.")

        active_tasks = (
            set(tasks)
            if tasks is not None
            else {"bonus_leafgate", "classification", "fusion", "gradcam", "detection", "segmentation"}
        )
        conf_th = conf_threshold if conf_threshold is not None else float(self.config["detection"]["default_conf_threshold"])
        mask_th = mask_threshold if mask_threshold is not None else float(self.config["segmentation"]["default_mask_threshold"])

        timing_ms: dict[str, float] = {}
        out: dict[str, Any] = {
            "image_size": [pil_img.width, pil_img.height],
            "leafgate": None,
            "classification": [],
            "option2": {},
            "gradcam": None,
            "gradcam_comparison": None,
            "detection": {},
            "segmentation": {},
            "timing_ms": timing_ms,
        }

        if "bonus_leafgate" in active_tasks:
            lg_res = self.classifier.predict_leafgate(pil_img)
            out["leafgate"] = lg_res
            timing_ms["leafgate_ms"] = round(lg_res["inference_ms"], 2)

        if "classification" in active_tasks or "fusion" in active_tasks:
            t0 = time.perf_counter()
            cls_res = self.classifier.predict_all(pil_img, selected_models=cls_models)
            timing_ms["classification_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            if "classification" in active_tasks:
                out["classification"] = cls_res["predictions"]

            if "fusion" in active_tasks:
                t1 = time.perf_counter()
                score_ens = self.fusion.predict_score_ensemble(cls_res["a2_probs"])
                feat_fus = self.fusion.predict_feature_fusion(pil_img, cls_res["deep_embeddings"])
                timing_ms["option2_fusion_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)
                out["option2"] = {
                    "score_ensemble": score_ens,
                    "feature_fusion": feat_fus,
                }

        if "gradcam" in active_tasks:
            # Side-by-side Vanilla EfficientNetB0 vs. LeafGate-EfficientNet Grad-CAM
            van_model = self.classifier.vanilla_ablation_model or self.classifier.a2_models.get("efficientnet_b0")
            if van_model is not None:
                cmp_res = generate_side_by_side_gradcam(
                    van_model,
                    self.classifier.leafgate_model,
                    pil_img,
                    class_names=self.config["classes"]["binary"],
                )
                out["gradcam_comparison"] = cmp_res
                timing_ms["gradcam_ms"] = round(cmp_res["total_ms"], 2)

            if gradcam_model in self.classifier.a2_models:
                if gradcam_model == "efficientnet_b0" and out["gradcam_comparison"] is not None:
                    out["gradcam"] = out["gradcam_comparison"]["vanilla"]
                else:
                    spec = self.config["classification"]["a2_models"][gradcam_model]
                    gcam = generate_gradcam(
                        gradcam_model,
                        self.classifier.a2_models[gradcam_model],
                        pil_img,
                        input_size=spec["input_size"],
                        class_names=self.config["classes"]["binary"],
                    )
                    out["gradcam"] = gcam
                    timing_ms["gradcam_ms"] = round(timing_ms.get("gradcam_ms", 0.0) + gcam["inference_ms"], 2)

        if "detection" in active_tasks:
            t0 = time.perf_counter()
            det_res = self.detector.predict(
                pil_img,
                selected_models=det_models,
                conf_threshold=conf_th,
                allow_preview_fallback=allow_preview_fallback,
            )
            out["detection"] = det_res
            timing_ms["detection_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        if "segmentation" in active_tasks:
            t0 = time.perf_counter()
            seg_res = self.segmenter.predict(
                pil_img,
                selected_models=seg_models,
                mask_threshold=mask_th,
                allow_preview_fallback=allow_preview_fallback,
            )
            out["segmentation"] = seg_res
            timing_ms["segmentation_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        timing_ms["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
        gc.collect()
        return out


_DEFAULT_PIPELINE: PlantCarePipeline | None = None


def analyze(image: Image.Image | np.ndarray | str | Path, **kwargs: Any) -> dict[str, Any]:
    """Module-level single entry point for running the unified PlantCare AI pipeline."""
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None:
        _DEFAULT_PIPELINE = PlantCarePipeline()
    return _DEFAULT_PIPELINE.analyze(image, **kwargs)
