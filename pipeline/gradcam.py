"""Grad-CAM explainability module for the A2 CNN classifiers."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from pipeline.utils import get_cls_transform, get_device


def _get_target_layer(model_key: str, model: nn.Module) -> nn.Module:
    if model_key == "efficientnet_b0":
        return model.features[-1]
    if model_key == "densenet121":
        return model.features.denseblock4
    if model_key == "resnet50":
        return model.layer4[-1]
    if model_key == "mobilenet_v2":
        return model.features[-1]
    raise ValueError(f"Grad-CAM target layer not defined for {model_key}")


def generate_gradcam(
    model_key: str,
    model: nn.Module,
    pil_img: Image.Image,
    input_size: int,
    class_names: list[str] = ("Healthy", "Diseased"),
) -> dict[str, Any]:
    """Compute Grad-CAM overlay for the predicted class of an A2 CNN model."""
    t0 = time.perf_counter()
    device = get_device()
    target_layer = _get_target_layer(model_key, model)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        activations.append(out.detach())

    def bwd_hook(_module: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        tensor = get_cls_transform(input_size)(pil_img).unsqueeze(0).to(device)
        model.zero_grad(set_to_none=True)
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        target_idx = int(torch.argmax(probs).item())
        score = logits[0, target_idx]
        score.backward()

        act = activations[0][0]      # [C, H, W]
        grad = gradients[0][0]       # [C, H, W]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()

        if cam.max() > 0:
            cam = cam / (cam.max() + 1e-8)

        orig_rgb = np.asarray(pil_img.convert("RGB"))
        cam_resized = cv2.resize(cam, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
        cam_uint8 = np.uint8(np.clip(cam_resized * 255.0, 0, 255))
        heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        blended = np.uint8(np.clip(0.58 * orig_rgb + 0.42 * heatmap_rgb, 0, 255))
        dt_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "status": "ok",
            "model_key": model_key,
            "target_class": class_names[target_idx],
            "confidence": float(probs[target_idx].item()),
            "overlay_image": Image.fromarray(blended),
            "heatmap_array": cam_resized,
            "inference_ms": dt_ms,
        }
    finally:
        h_fwd.remove()
        h_bwd.remove()
