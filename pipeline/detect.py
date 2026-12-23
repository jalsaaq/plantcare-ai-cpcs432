"""Object detection module for all 4 PlantSeg detectors with auto drop-in + low-RAM lazy loading."""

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
from torchvision import transforms
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    retinanet_resnet50_fpn_v2,
    ssd300_vgg16,
    _utils as det_utils,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchvision.models.detection.ssd import SSDClassificationHead

from pipeline.utils import get_device


def build_torchvision_detector(model_key: str, num_classes: int = 8) -> torch.nn.Module:
    """Build Faster R-CNN, RetinaNet v2, or SSD300 with 8 PlantSeg classes (7 diseases + bg)."""
    if model_key == "faster_rcnn":
        m = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=640, max_size=640, box_detections_per_img=150)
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
        m = ssd300_vgg16(weights=None, weights_backbone=None)
        in_ch = det_utils.retrieve_out_channels(m.backbone, (300, 300))
        m.head.classification_head = SSDClassificationHead(in_ch, m.anchor_generator.num_anchors_per_location(), num_classes)
        return m

    raise ValueError(f"Unsupported torchvision detector key: {model_key}")


def _color_lesion_preview_boxes(pil_img: Image.Image, max_boxes: int = 8) -> list[dict[str, Any]]:
    """Explicitly labeled visual preview when a heavy .pth detector checkpoint is not locally present."""
    rgb = np.asarray(pil_img.convert("RGB"))
    h_img, w_img = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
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
    line_w = max(2, min(canvas.width, canvas.height) // 160)
    color = (230, 126, 34) if is_fallback_preview else (220, 38, 38)
    font = ImageFont.load_default()

    for item in boxes:
        x1, y1, x2, y2 = item["box"]
        clean_lbl = str(item["label"]).replace("tomato_", "")
        label = f"{clean_lbl} {item['confidence']:.2f}"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
        tx, ty = max(0, x1), max(0, y1 - 14)
        draw.rectangle([tx, ty, tx + len(label) * 6 + 6, ty + 14], fill=color)
        draw.text((tx + 3, ty + 1), label, fill=(255, 255, 255), font=font)

    if is_fallback_preview:
        banner = "HSV Preview (drop heavy .pth from Drive into weights/ for this model)"
        draw.rectangle([0, 0, canvas.width, 18], fill=(30, 41, 59))
        draw.text((6, 3), banner, fill=(255, 255, 255), font=font)
    return canvas


class DetectionManager:
    """Loads lightweight YOLOv8n at startup and supports automatic drop-in lazy loading for heavy .pth detectors."""

    def __init__(self, config: dict[str, Any], base_dir: Path) -> None:
        self.config = config
        self.base_dir = base_dir
        self.weights_dir = base_dir / config["paths"]["weights_dir"]
        self.device = get_device()
        self.diseases = config["classes"]["plantseg_diseases"]
        self.id_to_disease = {i + 1: d for i, d in enumerate(self.diseases)}

        self.models: dict[str, Any] = {}
        self.weight_paths: dict[str, Path] = {}
        self.status: dict[str, str] = {}
        self._active_heavy_key: str | None = None
        self._scan_and_load_lightweight()

    def _resolve_weight_path(self, spec: dict[str, Any]) -> Path | None:
        candidates = [spec["weight_file"]] + list(spec.get("alternate_weight_files", []))
        for fn in candidates:
            p = self.weights_dir / fn
            if p.exists():
                return p
        return None

    def _scan_and_load_lightweight(self) -> None:
        det_cfg = self.config["detection"]["models"]
        for key, spec in det_cfg.items():
            wpath = self._resolve_weight_path(spec)
            if wpath is None:
                self.status[key] = "drive_archive_only"
                continue
            self.weight_paths[key] = wpath
            if key == "yolov8n" and importlib.util.find_spec("ultralytics") is None:
                self.status[key] = "missing_ultralytics_pkg"
                continue
            # Lazy-load detectors on first inference to keep startup latency and RAM minimal
            self.status[key] = "ready_drop_in"

    def _build_fallback_message(self, key: str, spec: dict[str, Any], allow_preview_fallback: bool) -> str:
        st_code = self.status.get(key, "drive_archive_only")
        if st_code == "missing_ultralytics_pkg":
            return (
                f"Optional package `ultralytics` is not installed; install it (`pip install ultralytics`) "
                f"to run trained {spec['display_name']} inference."
            )
        wfile = spec["weight_file"]
        if allow_preview_fallback:
            return (
                f"Optional heavy PlantSeg checkpoint `weights/{wfile}` is not present locally. "
                f"Showing an HSV color-threshold preview; drop the trained `.pth` checkpoint into `weights/` for live {spec['display_name']} inference."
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
        if key == "yolov8n":
            try:
                from ultralytics import YOLO
                self.models[key] = YOLO(str(wpath))
                self.status[key] = "loaded_trained"
                return True
            except ImportError:
                return False

        # Evict any previously loaded heavy detector before loading another (>140 MB each)
        if self._active_heavy_key is not None and self._active_heavy_key in self.models:
            del self.models[self._active_heavy_key]
            self.status[self._active_heavy_key] = "ready_drop_in"
            self._active_heavy_key = None
            gc.collect()

        model = build_torchvision_detector(key, num_classes=len(self.diseases) + 1)
        ckpt = torch.load(wpath, map_location="cpu", weights_only=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(state)
        model.to(self.device).eval()
        self.models[key] = model
        self._active_heavy_key = key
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
            if self._ensure_loaded(key):
                boxes = self._run_trained_detector(key, pil_img, conf_threshold)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                vis = draw_detections(pil_img, boxes, is_fallback_preview=False)
                outputs[key] = {
                    "name": spec["display_name"],
                    "member": spec["member"],
                    "weight_status": "loaded_trained",
                    "weight_file": self.weight_paths[key].name,
                    "is_fallback_preview": False,
                    "fallback_message": "",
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
                    "weight_status": self.status.get(key, "drive_archive_only"),
                    "weight_file": spec["weight_file"],
                    "is_fallback_preview": allow_preview_fallback,
                    "fallback_message": self._build_fallback_message(key, spec, allow_preview_fallback),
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
        with torch.inference_mode():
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
