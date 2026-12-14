"""Object detection module for all 4 PlantSeg detectors + optional visual lesion preview."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision import transforms
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    retinanet_resnet50_fpn_v2,
    ssd300_vgg16,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNetClassificationHead

from pipeline.utils import get_device


def build_torchvision_detector(model_key: str, num_classes: int = 8) -> torch.nn.Module:
    """Build Faster R-CNN, RetinaNet v2, or SSD300 with 8 PlantSeg classes (7 diseases + bg)."""
    if model_key == "faster_rcnn":
        m = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=640, max_size=640)
        in_f = m.roi_heads.box_predictor.cls_score.in_features
        m.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes)
        return m

    if model_key == "retinanet":
        m = retinanet_resnet50_fpn_v2(weights=None, weights_backbone=None, min_size=512, max_size=640)
        in_c = m.backbone.out_channels
        num_anchors = m.head.classification_head.num_anchors
        m.head.classification_head = RetinaNetClassificationHead(in_c, num_anchors, num_classes)
        return m

    if model_key == "ssd300":
        m = ssd300_vgg16(weights=None, weights_backbone=None, num_classes=num_classes)
        return m

    raise ValueError(f"Unsupported torchvision detector key: {model_key}")


def _color_lesion_preview_boxes(pil_img: Image.Image, max_boxes: int = 8) -> list[dict[str, Any]]:
    """Explicitly labeled visual preview when trained PlantSeg detector weights are not yet loaded.

    Uses LAB/HSV necrotic brown-yellow lesion thresholding to locate likely damaged spots.
    """
    rgb = np.asarray(pil_img.convert("RGB"))
    h_img, w_img = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Brown/yellow necrotic spots on leaves (excluding pure white/dark neutral background)
    mask_brown = cv2.inRange(hsv, np.array([8, 45, 25]), np.array([28, 255, 210]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(mask_brown, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(cleaned)
    min_area = max(60, int(0.0015 * h_img * w_img))
    max_area = int(0.45 * h_img * w_img)
    boxes = []
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if min_area <= area <= max_area:
            score = min(0.89, 0.35 + (area / (0.12 * h_img * w_img)))
            boxes.append({
                "box": [float(x), float(y), float(x + bw), float(y + bh)],
                "label": "lesion_preview",
                "confidence": float(round(score, 3)),
            })
    boxes.sort(key=lambda b: b["confidence"], reverse=True)
    return boxes[:max_boxes]


def draw_detections(
    pil_img: Image.Image,
    boxes: list[dict[str, Any]],
    is_fallback_preview: bool = False,
) -> Image.Image:
    """Draw bounding boxes and labels on a copy of the input image."""
    canvas = pil_img.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    line_w = max(2, min(canvas.width, canvas.height) // 180)
    color = (230, 126, 34) if is_fallback_preview else (220, 38, 38)
    font = ImageFont.load_default()

    for item in boxes:
        x1, y1, x2, y2 = item["box"]
        label = f"{item['label']} {item['confidence']:.2f}"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
        tx, ty = max(0, x1), max(0, y1 - 14)
        draw.rectangle([tx, ty, tx + len(label) * 6 + 6, ty + 14], fill=color)
        draw.text((tx + 3, ty + 1), label, fill=(255, 255, 255), font=font)

    if is_fallback_preview:
        banner = "HSV Preview Only (drop Colab .pth/.pt weights into weights/)"
        draw.rectangle([0, 0, canvas.width, 18], fill=(30, 41, 59))
        draw.text((6, 3), banner, fill=(255, 255, 255), font=font)
    return canvas


class DetectionManager:
    """Loads and runs the 4 PlantSeg object detectors when trained weights exist."""

    def __init__(self, config: dict[str, Any], base_dir: Path) -> None:
        self.config = config
        self.base_dir = base_dir
        self.weights_dir = base_dir / config["paths"]["weights_dir"]
        self.device = get_device()
        self.diseases = config["classes"]["plantseg_diseases"]
        self.id_to_disease = {i + 1: d for i, d in enumerate(self.diseases)}

        self.models: dict[str, Any] = {}
        self.status: dict[str, str] = {}
        self._load_all()

    def _load_all(self) -> None:
        det_cfg = self.config["detection"]["models"]
        for key, spec in det_cfg.items():
            wpath = self.weights_dir / spec["weight_file"]
            if not wpath.exists():
                self.status[key] = "pending_colab_weights"
                continue
            if key == "yolov8n":
                from ultralytics import YOLO
                self.models[key] = YOLO(str(wpath))
            else:
                model = build_torchvision_detector(key, num_classes=len(self.diseases) + 1)
                ckpt = torch.load(wpath, map_location="cpu", weights_only=False)
                state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
                model.load_state_dict(state)
                model.to(self.device).eval()
                self.models[key] = model
            self.status[key] = "loaded"

    def predict(
        self,
        pil_img: Image.Image,
        selected_models: list[str] | None = None,
        conf_threshold: float = 0.25,
        allow_preview_fallback: bool = True,
    ) -> dict[str, Any]:
        det_cfg = self.config["detection"]["models"]
        keys = selected_models if selected_models is not None else list(det_cfg.keys())
        outputs: dict[str, Any] = {}

        for key in keys:
            if key not in det_cfg:
                continue
            spec = det_cfg[key]
            t0 = time.perf_counter()
            if key in self.models:
                boxes = self._run_trained_detector(key, pil_img, conf_threshold)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                vis = draw_detections(pil_img, boxes, is_fallback_preview=False)
                outputs[key] = {
                    "name": spec["display_name"],
                    "member": spec["member"],
                    "weight_status": "loaded",
                    "is_fallback_preview": False,
                    "boxes": boxes,
                    "num_boxes": len(boxes),
                    "overlay_image": vis,
                    "inference_ms": dt_ms,
                }
            else:
                boxes = _color_lesion_preview_boxes(pil_img) if allow_preview_fallback else []
                dt_ms = (time.perf_counter() - t0) * 1000.0
                vis = draw_detections(pil_img, boxes, is_fallback_preview=True) if allow_preview_fallback else pil_img.copy()
                outputs[key] = {
                    "name": spec["display_name"],
                    "member": spec["member"],
                    "weight_status": "pending_colab_weights",
                    "is_fallback_preview": allow_preview_fallback,
                    "boxes": boxes,
                    "num_boxes": len(boxes),
                    "overlay_image": vis,
                    "inference_ms": dt_ms,
                }
        return outputs

    def _run_trained_detector(
        self,
        key: str,
        pil_img: Image.Image,
        conf_threshold: float,
    ) -> list[dict[str, Any]]:
        boxes_out: list[dict[str, Any]] = []
        if key == "yolov8n":
            res = self.models[key].predict(pil_img, conf=conf_threshold, verbose=False)[0]
            names = res.names
            for b in res.boxes:
                conf = float(b.conf[0].item())
                cls_id = int(b.cls[0].item())
                xyxy = [float(v) for v in b.xyxy[0].tolist()]
                boxes_out.append({
                    "box": xyxy,
                    "label": str(names.get(cls_id, f"class_{cls_id}")),
                    "confidence": round(conf, 4),
                })
            return boxes_out

        tensor = transforms.ToTensor()(pil_img.convert("RGB")).to(self.device)
        with torch.no_grad():
            pred = self.models[key]([tensor])[0]
        scores = pred["scores"].cpu().numpy()
        labels = pred["labels"].cpu().numpy()
        coords = pred["boxes"].cpu().numpy()
        for box, lab, sc in zip(coords, labels, scores):
            if float(sc) >= conf_threshold:
                boxes_out.append({
                    "box": [float(v) for v in box.tolist()],
                    "label": self.id_to_disease.get(int(lab), f"class_{int(lab)}"),
                    "confidence": round(float(sc), 4),
                })
        return boxes_out
