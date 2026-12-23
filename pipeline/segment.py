"""Semantic segmentation module for all 4 PlantSeg binary lesion models with lazy low-RAM drop-in."""

from __future__ import annotations

import gc
import importlib.util
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision.models.segmentation import fcn_resnet50

from pipeline.utils import get_device, get_seg_transform


def build_segmenter(model_key: str) -> torch.nn.Module:
    """Instantiate one of the 4 binary lesion segmentation architectures."""
    if model_key != "fcn_resnet50":
        import segmentation_models_pytorch as smp
    if model_key == "unet_resnet34":
        return smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    if model_key == "deeplabv3plus_resnet50":
        return smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=1)
    if model_key == "fcn_resnet50":
        m = fcn_resnet50(weights=None, weights_backbone=None, aux_loss=True)
        m.classifier[4] = torch.nn.Conv2d(512, 1, kernel_size=1)
        if m.aux_classifier is not None:
            m.aux_classifier[4] = torch.nn.Conv2d(256, 1, kernel_size=1)
        return m
    if model_key == "fpn_resnet34":
        return smp.FPN(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    raise ValueError(f"Unsupported segmenter key: {model_key}")


def _color_lesion_preview_mask(pil_img: Image.Image) -> np.ndarray:
    """Explicitly labeled HSV preview mask used only when heavy .pth weights are absent."""
    rgb = np.asarray(pil_img.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask_brown = cv2.inRange(hsv, np.array([8, 45, 25]), np.array([28, 255, 210]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(mask_brown, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    return (cleaned > 0).astype(np.uint8)


def draw_mask_overlay(
    pil_img: Image.Image,
    binary_mask: np.ndarray,
    is_fallback_preview: bool = False,
) -> Image.Image:
    """Overlay binary lesion mask in crimson (or amber for preview) onto the input leaf photo."""
    rgb = np.asarray(pil_img.convert("RGB")).copy()
    if binary_mask.shape[:2] != (rgb.shape[0], rgb.shape[1]):
        binary_mask = cv2.resize(binary_mask.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

    overlay_color = np.array([230, 126, 34] if is_fallback_preview else [220, 38, 38], dtype=np.float32)
    mask_bool = binary_mask > 0
    if np.any(mask_bool):
        blended = rgb.astype(np.float32)
        blended[mask_bool] = 0.50 * blended[mask_bool] + 0.50 * overlay_color
        rgb = np.uint8(np.clip(blended, 0, 255))

    out = Image.fromarray(rgb)
    if is_fallback_preview:
        draw = ImageDraw.Draw(out)
        draw.rectangle([0, 0, out.width, 18], fill=(30, 41, 59))
        draw.text((6, 3), "HSV Mask Preview (drop heavy .pth from Drive into weights/)", fill=(255, 255, 255), font=ImageFont.load_default())
    return out


class SegmentationManager:
    """Detects and lazily loads all 4 PlantSeg binary lesion segmentation checkpoints (low-RAM safe)."""

    def __init__(self, config: dict[str, Any], base_dir: Path) -> None:
        self.config = config
        self.base_dir = base_dir
        self.weights_dir = base_dir / config["paths"]["weights_dir"]
        self.device = get_device()
        self.models: dict[str, torch.nn.Module] = {}
        self.weight_paths: dict[str, Path] = {}
        self.status: dict[str, str] = {}
        self._active_key: str | None = None
        self._scan_weights()

    def _resolve_weight_path(self, spec: dict[str, Any]) -> Path | None:
        candidates = [spec["weight_file"]] + list(spec.get("alternate_weight_files", []))
        for fn in candidates:
            p = self.weights_dir / fn
            if p.exists():
                return p
        return None

    def _scan_weights(self) -> None:
        seg_cfg = self.config["segmentation"]["models"]
        has_smp = importlib.util.find_spec("segmentation_models_pytorch") is not None
        for key, spec in seg_cfg.items():
            wpath = self._resolve_weight_path(spec)
            if wpath is None:
                self.status[key] = "drive_archive_only"
            else:
                self.weight_paths[key] = wpath
                if key != "fcn_resnet50" and not has_smp:
                    self.status[key] = "missing_smp_pkg"
                else:
                    self.status[key] = "ready_drop_in"

    def _build_fallback_message(self, key: str, spec: dict[str, Any], allow_preview_fallback: bool) -> str:
        st_code = self.status.get(key, "drive_archive_only")
        if st_code == "missing_smp_pkg":
            return (
                f"Optional package `segmentation-models-pytorch` is not installed; install it "
                f"(`pip install segmentation-models-pytorch`) to run trained {spec['display_name']} inference."
            )
        wfile = spec["weight_file"]
        if allow_preview_fallback:
            return (
                f"Optional heavy PlantSeg checkpoint `weights/{wfile}` is not present locally. "
                f"Showing an HSV mask preview; drop the trained `.pth` checkpoint into `weights/` for live {spec['display_name']} inference."
            )
        return (
            f"Optional heavy PlantSeg checkpoint `weights/{wfile}` is not present locally and HSV preview fallback is disabled. "
            f"Drop the trained `.pth` checkpoint into `weights/` to run live {spec['display_name']} inference."
        )

    def _ensure_loaded(self, key: str) -> bool:
        if key in self.models:
            return True
        wpath = self.weight_paths.get(key)
        if wpath is None or not wpath.exists():
            return False

        # Keep only one heavy segmenter resident in memory at a time
        if self._active_key is not None and self._active_key in self.models:
            del self.models[self._active_key]
            self.status[self._active_key] = "ready_drop_in"
            self._active_key = None
            gc.collect()

        try:
            model = build_segmenter(key)
        except ImportError:
            self.status[key] = "missing_smp_pkg"
            return False

        ckpt = torch.load(wpath, map_location="cpu", weights_only=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(state, strict=False)
        model.to(self.device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.models[key] = model
        self._active_key = key
        self.status[key] = "loaded_trained"
        del ckpt, state
        gc.collect()
        return True

    def is_trained_available(self, key: str) -> bool:
        return self.status.get(key) in ("loaded_trained", "ready_drop_in")

    def predict(
        self,
        pil_img: Image.Image,
        selected_models: list[str] | None = None,
        mask_threshold: float = 0.50,
        allow_preview_fallback: bool = True,
    ) -> dict[str, Any]:
        seg_cfg = self.config["segmentation"]["models"]
        keys = selected_models if selected_models is not None else list(seg_cfg.keys())
        outputs: dict[str, Any] = {}

        for key in keys:
            if key not in seg_cfg:
                continue
            spec = seg_cfg[key]
            t0 = time.perf_counter()
            if self._ensure_loaded(key):
                tensor = get_seg_transform(spec["input_size"])(pil_img).unsqueeze(0).to(self.device)
                with torch.inference_mode():
                    out = self.models[key](tensor)
                    logits = out["out"] if isinstance(out, dict) else out
                    prob_map = torch.sigmoid(logits)[0, 0].cpu().numpy()
                del tensor, out, logits
                mask = (prob_map >= mask_threshold).astype(np.uint8)
                mask = cv2.resize(mask, (pil_img.width, pil_img.height), interpolation=cv2.INTER_NEAREST)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                lesion_pct = float(mask.mean() * 100.0)
                vis = draw_mask_overlay(pil_img, mask, is_fallback_preview=False)
                outputs[key] = {
                    "name": spec["display_name"],
                    "member": spec["member"],
                    "weight_status": "loaded_trained",
                    "weight_file": self.weight_paths[key].name,
                    "is_fallback_preview": False,
                    "fallback_message": "",
                    "mask": mask,
                    "lesion_area_pct": round(lesion_pct, 2),
                    "overlay_image": vis,
                    "inference_ms": dt_ms,
                }
            else:
                mask = _color_lesion_preview_mask(pil_img) if allow_preview_fallback else np.zeros((pil_img.height, pil_img.width), dtype=np.uint8)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                lesion_pct = float(mask.mean() * 100.0)
                vis = draw_mask_overlay(pil_img, mask, is_fallback_preview=True) if allow_preview_fallback else pil_img.copy()
                outputs[key] = {
                    "name": spec["display_name"],
                    "member": spec["member"],
                    "weight_status": self.status.get(key, "drive_archive_only"),
                    "weight_file": spec["weight_file"],
                    "is_fallback_preview": allow_preview_fallback,
                    "fallback_message": self._build_fallback_message(key, spec, allow_preview_fallback),
                    "mask": mask,
                    "lesion_area_pct": round(lesion_pct, 2),
                    "overlay_image": vis,
                    "inference_ms": dt_ms,
                }
        return outputs
