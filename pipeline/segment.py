"""Semantic segmentation module for all 4 PlantSeg binary lesion models."""

from __future__ import annotations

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
        # Imported only when a trained segmentation weight file exists, since it is a heavy import.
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
    """Explicitly labeled HSV preview mask used only when Colab .pth weights are absent."""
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
        draw.text((6, 3), "HSV Mask Preview Only (drop Colab .pth weights into weights/)", fill=(255, 255, 255), font=ImageFont.load_default())
    return out


class SegmentationManager:
    """Loads and runs all 4 PlantSeg binary lesion segmentation models."""

    def __init__(self, config: dict[str, Any], base_dir: Path) -> None:
        self.config = config
        self.base_dir = base_dir
        self.weights_dir = base_dir / config["paths"]["weights_dir"]
        self.device = get_device()
        self.models: dict[str, torch.nn.Module] = {}
        self.status: dict[str, str] = {}
        self._load_all()

    def _load_all(self) -> None:
        seg_cfg = self.config["segmentation"]["models"]
        for key, spec in seg_cfg.items():
            wpath = self.weights_dir / spec["weight_file"]
            if not wpath.exists():
                self.status[key] = "pending_colab_weights"
                continue
            model = build_segmenter(key)
            ckpt = torch.load(wpath, map_location="cpu", weights_only=False)
            state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            model.load_state_dict(state, strict=False)
            model.to(self.device).eval()
            self.models[key] = model
            self.status[key] = "loaded"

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
            if key in self.models:
                tensor = get_seg_transform(spec["input_size"])(pil_img).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    out = self.models[key](tensor)
                    logits = out["out"] if isinstance(out, dict) else out
                    prob_map = torch.sigmoid(logits)[0, 0].cpu().numpy()
                mask = (prob_map >= mask_threshold).astype(np.uint8)
                mask = cv2.resize(mask, (pil_img.width, pil_img.height), interpolation=cv2.INTER_NEAREST)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                lesion_pct = float(mask.mean() * 100.0)
                vis = draw_mask_overlay(pil_img, mask, is_fallback_preview=False)
                outputs[key] = {
                    "name": spec["display_name"],
                    "member": spec["member"],
                    "weight_status": "loaded",
                    "is_fallback_preview": False,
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
                    "weight_status": "pending_colab_weights",
                    "is_fallback_preview": allow_preview_fallback,
                    "mask": mask,
                    "lesion_area_pct": round(lesion_pct, 2),
                    "overlay_image": vis,
                    "inference_ms": dt_ms,
                }
        return outputs
