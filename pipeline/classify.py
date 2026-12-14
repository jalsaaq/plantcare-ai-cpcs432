"""Classification module covering A1 classical models, A1 scratch CNNs, and A2 pretrained CNNs."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

from pipeline.utils import (
    extract_gabor,
    extract_hog,
    extract_lbp,
    get_cls_transform,
    get_device,
)


class ScratchCNN(nn.Module):
    """Compact 64x64 3-block CNN matching Assignment 1 scratch CNN baselines."""

    def __init__(self, use_dropout: bool = True, dropout_p: float = 0.5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.drop = nn.Dropout(dropout_p) if use_dropout else nn.Identity()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(inplace=True),
            self.drop,
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_a2_classifier(model_key: str, dropout: float = 0.4, pretrained_backbone: bool = True) -> nn.Module:
    """Instantiate one of the four group members' Assignment 2 classification architectures."""
    if model_key == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        m = models.efficientnet_b0(weights=w)
        in_f = m.classifier[1].in_features
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 2))
        return m

    if model_key == "densenet121":
        w = models.DenseNet121_Weights.DEFAULT if pretrained_backbone else None
        m = models.densenet121(weights=w)
        in_f = m.classifier.in_features
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 2))
        return m

    if model_key == "resnet50":
        w = models.ResNet50_Weights.DEFAULT if pretrained_backbone else None
        m = models.resnet50(weights=w)
        in_f = m.fc.in_features
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 2))
        return m

    if model_key == "mobilenet_v2":
        w = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        m = models.mobilenet_v2(weights=w)
        in_f = m.classifier[1].in_features
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 2))
        return m

    raise ValueError(f"Unknown A2 classifier key: {model_key}")


def get_head_module(model_key: str, model: nn.Module) -> nn.Module:
    """Return the final classification head module for a given A2 architecture."""
    if model_key == "resnet50":
        return model.fc
    return model.classifier


def extract_pooled_features(model_key: str, model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Extract penultimate pooled embeddings before the classification head."""
    if model_key == "efficientnet_b0":
        feat = model.features(x)
        feat = model.avgpool(feat)
        return torch.flatten(feat, 1)
    if model_key == "densenet121":
        feat = model.features(x)
        feat = F.relu(feat, inplace=True)
        feat = F.adaptive_avg_pool2d(feat, (1, 1))
        return torch.flatten(feat, 1)
    if model_key == "resnet50":
        x = model.conv1(x)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
        x = model.avgpool(x)
        return torch.flatten(x, 1)
    if model_key == "mobilenet_v2":
        feat = model.features(x)
        feat = F.adaptive_avg_pool2d(feat, (1, 1))
        return torch.flatten(feat, 1)
    raise ValueError(f"Unknown model key: {model_key}")


class ClassificationManager:
    """Loads and runs all A1 classical, A1 CNN, and A2 pretrained classifiers."""

    def __init__(self, config: dict[str, Any], base_dir: Path) -> None:
        self.config = config
        self.base_dir = base_dir
        self.weights_dir = base_dir / config["paths"]["weights_dir"]
        self.device = get_device()
        self.class_names = config["classes"]["binary"]  # ["Healthy", "Diseased"]

        self.a2_models: dict[str, nn.Module] = {}
        self.a2_status: dict[str, str] = {}
        self.a2_transforms: dict[str, transforms.Compose] = {}

        self.a1_cnns: dict[str, nn.Module] = {}
        self.a1_cnn_status: dict[str, str] = {}
        self.a1_cnn_transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ])

        self.a1_classical: dict[str, Any] = {}
        self.a1_classical_status: dict[str, str] = {}

        self._load_all()

    def _load_all(self) -> None:
        cls_cfg = self.config["classification"]

        # Load A2 pretrained classifiers
        for key, spec in cls_cfg["a2_models"].items():
            self.a2_transforms[key] = get_cls_transform(spec["input_size"])
            wpath = self.weights_dir / spec["weight_file"]
            if not wpath.exists():
                self.a2_status[key] = "missing_weights"
                continue
            ckpt = torch.load(wpath, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and ckpt.get("mode") == "head_only":
                model = build_a2_classifier(key, dropout=spec["dropout"], pretrained_backbone=True)
                head = get_head_module(key, model)
                head.load_state_dict(ckpt["head_state_dict"])
                self.a2_status[key] = "loaded_frozen_head_local"
            else:
                model = build_a2_classifier(key, dropout=spec["dropout"], pretrained_backbone=False)
                state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
                model.load_state_dict(state)
                self.a2_status[key] = "loaded_finetuned"
            model.to(self.device).eval()
            self.a2_models[key] = model

        # Load A1 scratch CNNs
        for key, spec in cls_cfg["a1_cnn_models"].items():
            wpath = self.weights_dir / spec["weight_file"]
            if not wpath.exists():
                self.a1_cnn_status[key] = "missing_weights"
                continue
            use_drop = key == "cnn_with_dropout"
            model = ScratchCNN(use_dropout=use_drop)
            ckpt = torch.load(wpath, map_location="cpu", weights_only=False)
            state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            model.load_state_dict(state)
            model.to(self.device).eval()
            self.a1_cnns[key] = model
            self.a1_cnn_status[key] = "loaded"

        # Load A1 classical sklearn models
        for key, spec in cls_cfg["a1_classical_models"].items():
            wpath = self.weights_dir / spec["weight_file"]
            if not wpath.exists():
                self.a1_classical_status[key] = "missing_weights"
                continue
            self.a1_classical[key] = joblib.load(wpath)
            self.a1_classical_status[key] = "loaded"

    def predict_all(
        self,
        pil_img: Image.Image,
        selected_models: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run selected (or all) classification models and collect A2 deep embeddings."""
        cls_cfg = self.config["classification"]
        results: list[dict[str, Any]] = []
        a2_probs: dict[str, float] = {}
        deep_embeddings: dict[str, np.ndarray] = {}

        # Always compute A2 models (or filter if requested, while keeping embeddings for Option 2)
        for key, spec in cls_cfg["a2_models"].items():
            if key not in self.a2_models:
                continue
            t0 = time.perf_counter()
            tensor = self.a2_transforms[key](pil_img).unsqueeze(0).to(self.device)
            model = self.a2_models[key]
            with torch.no_grad():
                emb = extract_pooled_features(key, model, tensor)
                logits = get_head_module(key, model)(emb)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            prob_diseased = float(probs[1])
            pred_idx = int(prob_diseased >= 0.5)
            conf = float(probs[pred_idx])
            a2_probs[key] = prob_diseased
            deep_embeddings[key] = emb.squeeze(0).cpu().numpy().astype(np.float32)

            if selected_models is None or key in selected_models:
                results.append({
                    "key": key,
                    "name": spec["display_name"],
                    "member": spec["member"],
                    "stage": "A2 Pretrained",
                    "label": self.class_names[pred_idx],
                    "prob_diseased": prob_diseased,
                    "confidence": conf,
                    "inference_ms": dt_ms,
                    "weight_status": self.a2_status[key],
                })

        # A1 Scratch CNNs
        for key, spec in cls_cfg["a1_cnn_models"].items():
            if key not in self.a1_cnns:
                continue
            if selected_models is not None and key not in selected_models:
                continue
            t0 = time.perf_counter()
            tensor = self.a1_cnn_transform(pil_img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self.a1_cnns[key](tensor), dim=1)[0].cpu().numpy()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            prob_diseased = float(probs[1])
            pred_idx = int(prob_diseased >= 0.5)
            results.append({
                "key": key,
                "name": spec["display_name"],
                "member": spec["member"],
                "stage": "A1 Scratch CNN",
                "label": self.class_names[pred_idx],
                "prob_diseased": prob_diseased,
                "confidence": float(probs[pred_idx]),
                "inference_ms": dt_ms,
                "weight_status": self.a1_cnn_status[key],
            })

        # A1 Classical Models (compute features on demand)
        feat_cache: dict[str, np.ndarray] = {}
        for key, spec in cls_cfg["a1_classical_models"].items():
            if key not in self.a1_classical:
                continue
            if selected_models is not None and key not in selected_models:
                continue
            ftype = spec["feature"]
            t0 = time.perf_counter()
            if ftype not in feat_cache:
                if ftype == "hog":
                    feat_cache[ftype] = extract_hog(pil_img)
                elif ftype == "lbp":
                    feat_cache[ftype] = extract_lbp(pil_img)
                elif ftype == "gabor":
                    feat_cache[ftype] = extract_gabor(pil_img)
            x_vec = feat_cache[ftype].reshape(1, -1)
            clf = self.a1_classical[key]
            probs = clf.predict_proba(x_vec)[0]
            dt_ms = (time.perf_counter() - t0) * 1000.0
            prob_diseased = float(probs[1])
            pred_idx = int(prob_diseased >= 0.5)
            results.append({
                "key": key,
                "name": spec["display_name"],
                "member": spec["member"],
                "stage": "A1 Classical",
                "label": self.class_names[pred_idx],
                "prob_diseased": prob_diseased,
                "confidence": float(probs[pred_idx]),
                "inference_ms": dt_ms,
                "weight_status": self.a1_classical_status[key],
            })

        return {
            "predictions": results,
            "a2_probs": a2_probs,
            "deep_embeddings": deep_embeddings,
        }
