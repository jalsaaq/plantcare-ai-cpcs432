"""Grad-CAM explainability module for A2 CNN classifiers and Bonus LeafGate-EfficientNet."""

from __future__ import annotations

import gc
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from pipeline.utils import get_cls_transform, get_device

_GRADCAM_LOCK = threading.Lock()


def _get_target_layer(model_key: str, model: nn.Module) -> nn.Module:
    if hasattr(model, "get_gradcam_target_layer"):
        return model.get_gradcam_target_layer()
    if model_key == "efficientnet_b0":
        return model.features[-1]
    if model_key == "densenet121":
        return model.features.denseblock4
    if model_key == "resnet50":
        return model.layer4[-1]
    if model_key == "mobilenet_v2":
        return model.features[-1]
    raise ValueError(f"Grad-CAM target layer not defined for {model_key}")


def _border_clutter_ratio(cam_2d: np.ndarray, border_frac: float = 0.15) -> float:
    """Fraction of total Grad-CAM activation energy falling along outer image borders (soil/clutter proxy)."""
    h, w = cam_2d.shape
    bh, bw = max(1, int(h * border_frac)), max(1, int(w * border_frac))
    total = float(cam_2d.sum()) + 1e-8
    mask = np.ones((h, w), dtype=bool)
    mask[bh : h - bh, bw : w - bw] = False
    return float(cam_2d[mask].sum() / total)


def generate_gradcam(
    model_key: str,
    model: nn.Module,
    pil_img: Image.Image,
    input_size: int,
    class_names: list[str] | tuple[str, ...] = ("Healthy", "Diseased"),
) -> dict[str, Any]:
    """Compute Grad-CAM overlay for the predicted class without parameter gradient buffers."""
    t0 = time.perf_counter()
    device = get_device()
    target_layer = _get_target_layer(model_key, model)

    owner_tid = threading.get_ident()
    captured: list[torch.Tensor] = []

    def fwd_hook(_module: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor | None:
        if threading.get_ident() != owner_tid or not torch.is_grad_enabled():
            return None
        act_leaf = out.detach().requires_grad_(True)
        captured.append(act_leaf)
        return act_leaf

    tensor = logits = probs = score = act = grad = weights = cam = None

    with _GRADCAM_LOCK:
        h_fwd = target_layer.register_forward_hook(fwd_hook)
        try:
            tensor = get_cls_transform(input_size)(pil_img).unsqueeze(0).to(device)
            with torch.enable_grad():
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1)[0].detach()
                target_idx = int(torch.argmax(probs).item())
                score = logits[0, target_idx]
                if captured:
                    act = captured[-1]
                    grad_tuple = torch.autograd.grad(score, act, allow_unused=True)
                    grad = grad_tuple[0] if grad_tuple else None

            if act is not None and grad is not None:
                weights = grad[0].detach().mean(dim=(1, 2), keepdim=True)
                cam = torch.relu((weights * act[0].detach()).sum(dim=0)).cpu().numpy()
            elif act is not None:
                cam = torch.relu(act[0].detach().mean(dim=0)).cpu().numpy()
            else:
                cam = np.zeros((7, 7), dtype=np.float32)

            if cam.max() > 0:
                cam = cam / (cam.max() + 1e-8)

            orig_rgb = np.asarray(pil_img.convert("RGB"))
            cam_resized = cv2.resize(cam, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
            cam_uint8 = np.uint8(np.clip(cam_resized * 255.0, 0, 255))
            heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
            blended = np.uint8(np.clip(np.float32(0.58) * orig_rgb + np.float32(0.42) * heatmap_rgb, 0, 255))
            confidence = float(probs[target_idx].item())
            dt_ms = (time.perf_counter() - t0) * 1000.0

            return {
                "status": "ok",
                "model_key": model_key,
                "target_class": class_names[target_idx],
                "confidence": confidence,
                "overlay_image": Image.fromarray(blended),
                "heatmap_array": cam_resized,
                "border_attention_pct": round(_border_clutter_ratio(cam_resized) * 100.0, 1),
                "inference_ms": dt_ms,
            }
        finally:
            h_fwd.remove()
            captured.clear()
            del tensor, logits, probs, score, act, grad, weights, cam
            gc.collect()


def generate_side_by_side_gradcam(
    vanilla_model: nn.Module,
    leafgate_model: nn.Module | None,
    pil_img: Image.Image,
    class_names: list[str] | tuple[str, ...] = ("Healthy", "Diseased"),
) -> dict[str, Any]:
    """Generate side-by-side Vanilla EfficientNetB0 vs. LeafGate-EfficientNet Grad-CAM."""
    van_key = "vanilla_efficientnet_b0" if hasattr(vanilla_model, "get_gradcam_target_layer") else "efficientnet_b0"
    vanilla_res = generate_gradcam(van_key, vanilla_model, pil_img, input_size=224, class_names=class_names)
    if leafgate_model is None:
        return {
            "status": "vanilla_only",
            "vanilla": vanilla_res,
            "leafgate": None,
            "total_ms": vanilla_res["inference_ms"],
        }
    lg_res = generate_gradcam("leafgate_efficientnet", leafgate_model, pil_img, input_size=224, class_names=class_names)
    return {
        "status": "ok",
        "vanilla": vanilla_res,
        "leafgate": lg_res,
        "border_delta_pct": round(lg_res["border_attention_pct"] - vanilla_res["border_attention_pct"], 1),
        "total_ms": vanilla_res["inference_ms"] + lg_res["inference_ms"],
    }
