"""Classification module covering Bonus LeafGate-EfficientNet, A1 models, and A2 pretrained CNNs."""

from __future__ import annotations

import gc
import pickle
import re
import time
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

from pipeline.proposed_model import LeafGateEfficientNet, load_leafgate_checkpoint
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


def _normalize_densenet_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Apply torchvision's legacy DenseNet checkpoint key renaming without copying tensor data."""
    pattern = re.compile(
        r"^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\.(?:weight|bias|running_mean|running_var))$"
    )
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        res = pattern.match(k)
        new_k = res.group(1) + res.group(2) if res else k
        out[new_k] = v
    return out


def _attach_cpu_head_and_buffers(model_key: str, model: nn.Module, dropout: float, head_state: dict[str, Any]) -> None:
    """Replace meta head with CPU head weights and initialize any missing BatchNorm buffers."""
    if model_key == "resnet50":
        in_f = model.fc[-1].in_features
        head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 2))
        head.load_state_dict(head_state)
        model.fc = head
    else:
        in_f = model.classifier[-1].in_features
        head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 2))
        head.load_state_dict(head_state)
        model.classifier = head

    for mod in model.modules():
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type == "meta":
                mod._buffers[bname] = torch.zeros(buf.shape, dtype=buf.dtype, device="cpu")


def load_a2_classifier_low_mem(
    model_key: str,
    ckpt: dict[str, Any],
    dropout: float,
    device: torch.device,
) -> tuple[nn.Module, str]:
    """Load an A2 classifier with minimal duplicate tensor allocation using meta+mmap."""
    weight_enums = {
        "efficientnet_b0": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        "densenet121": models.DenseNet121_Weights.DEFAULT,
        "resnet50": models.ResNet50_Weights.DEFAULT,
        "mobilenet_v2": models.MobileNet_V2_Weights.IMAGENET1K_V1,
    }
    if isinstance(ckpt, dict) and ckpt.get("mode") == "head_only":
        w_enum = weight_enums[model_key]
        hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
        hub_dir.mkdir(parents=True, exist_ok=True)
        cached = hub_dir / w_enum.url.split("/")[-1]
        if not cached.exists() or cached.stat().st_size < 1024:
            cached.unlink(missing_ok=True)
            torch.hub.download_url_to_file(w_enum.url, str(cached), progress=False)

        with torch.device("meta"):
            model = build_a2_classifier(model_key, dropout=dropout, pretrained_backbone=False)
        try:
            sd = torch.load(cached, map_location="cpu", weights_only=True, mmap=True)
        except (RuntimeError, pickle.UnpicklingError, EOFError, OSError):
            try:
                # Legacy torchvision checkpoints (e.g., densenet121) use non-zip pickle format
                sd = torch.load(cached, map_location="cpu", weights_only=False)
            except (RuntimeError, pickle.UnpicklingError, EOFError, OSError):
                # Re-download once if a previous run left a partial/corrupted cache file
                cached.unlink(missing_ok=True)
                torch.hub.download_url_to_file(w_enum.url, str(cached), progress=False)
                sd = torch.load(cached, map_location="cpu", weights_only=False)
        if model_key == "densenet121":
            sd = _normalize_densenet_keys(sd)
        head_prefix = "fc." if model_key == "resnet50" else "classifier."
        backbone_sd = {k: v for k, v in sd.items() if not k.startswith(head_prefix)}
        model.load_state_dict(backbone_sd, strict=False, assign=True)
        _attach_cpu_head_and_buffers(model_key, model, dropout, ckpt["head_state_dict"])
        del sd, backbone_sd
        status = "loaded_frozen_head_local"
    else:
        with torch.device("meta"):
            model = build_a2_classifier(model_key, dropout=dropout, pretrained_backbone=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(state, assign=True)
        del state
        status = "loaded_finetuned_gpu"

    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    gc.collect()
    return model, status


def _render_gate_overlay(pil_img: Image.Image, gate_tensor: torch.Tensor) -> Image.Image:
    """Overlay the differentiable Color-Prior Spatial Lesion Gate map onto the input leaf."""
    gmap = gate_tensor[0, 0].detach().cpu().numpy()
    gmin, gmax = float(gmap.min()), float(gmap.max())
    if gmax > gmin:
        gmap = (gmap - gmin) / (gmax - gmin + 1e-8)
    orig = np.asarray(pil_img.convert("RGB"))
    g_rs = cv2.resize(gmap, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_CUBIC)
    heat_bgr = cv2.applyColorMap(np.uint8(np.clip(g_rs * 255.0, 0, 255)), cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = np.uint8(np.clip(0.55 * orig + 0.45 * heat_rgb, 0, 255))
    return Image.fromarray(blended)


class ClassificationManager:
    """Loads and runs Bonus LeafGate-EfficientNet, A1 classical, A1 CNN, and A2 pretrained classifiers."""

    def __init__(self, config: dict[str, Any], base_dir: Path) -> None:
        self.config = config
        self.base_dir = base_dir
        self.weights_dir = base_dir / config["paths"]["weights_dir"]
        self.device = get_device()
        self.class_names = config["classes"]["binary"]  # ["Healthy", "Diseased"]

        # Bonus Option 1: LeafGate-EfficientNet (+ controlled Vanilla ablation checkpoint)
        self.leafgate_model: LeafGateEfficientNet | None = None
        self.leafgate_meta: dict[str, Any] = {}
        self.leafgate_status: str = "pending_colab_bonus_weights"
        self.leafgate_weight_file: str = ""
        self.vanilla_ablation_model: LeafGateEfficientNet | None = None
        self.vanilla_ablation_status: str = "not_loaded"
        self.leafgate_transform = get_cls_transform(224)

        self.a2_models: dict[str, nn.Module] = {}
        self.a2_status: dict[str, str] = {}
        self.a2_weight_files: dict[str, str] = {}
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

    def _resolve_a2_weight(self, spec: dict[str, Any]) -> Path | None:
        """Prefer full GPU fine-tuned member checkpoint if dropped in; else use default local file."""
        for alt in spec.get("alternate_weight_files", []):
            p_alt = self.weights_dir / alt
            if p_alt.exists():
                return p_alt
        p_def = self.weights_dir / spec["weight_file"]
        return p_def if p_def.exists() else None

    def _load_all(self) -> None:
        # 1) Load Bonus Option 1: LeafGate-EfficientNet (and optional Vanilla ablation baseline)
        bonus_cfg = self.config.get("proposed_bonus", {})
        if bonus_cfg:
            self.leafgate_transform = get_cls_transform(int(bonus_cfg.get("input_size", 224)))
            lg_path = self.weights_dir / bonus_cfg.get("weight_file", "leafgate_efficientnet_best.pth")
            if lg_path.exists():
                self.leafgate_model, self.leafgate_meta = load_leafgate_checkpoint(lg_path, device=self.device)
                self.leafgate_status = "loaded_bonus_gpu"
                self.leafgate_weight_file = lg_path.name
            van_path = self.weights_dir / bonus_cfg.get("vanilla_ablation_file", "vanilla_efficientnet_b0_ablation.pth")
            if van_path.exists():
                self.vanilla_ablation_model, _ = load_leafgate_checkpoint(van_path, device=self.device)
                self.vanilla_ablation_status = "loaded_ablation_baseline"

        cls_cfg = self.config["classification"]

        # 2) Load A2 pretrained classifiers
        for key, spec in cls_cfg["a2_models"].items():
            self.a2_transforms[key] = get_cls_transform(spec["input_size"])
            wpath = self._resolve_a2_weight(spec)
            if wpath is None:
                self.a2_status[key] = "missing_weights"
                self.a2_weight_files[key] = "missing"
                continue
            ckpt = torch.load(wpath, map_location="cpu", weights_only=False)
            model, status = load_a2_classifier_low_mem(key, ckpt, dropout=spec["dropout"], device=self.device)
            self.a2_models[key] = model
            self.a2_status[key] = status
            self.a2_weight_files[key] = wpath.name
            del ckpt
            gc.collect()

        # 3) Load A1 scratch CNNs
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

        # 4) Load A1 classical sklearn models
        for key, spec in cls_cfg["a1_classical_models"].items():
            wpath = self.weights_dir / spec["weight_file"]
            if not wpath.exists():
                self.a1_classical_status[key] = "missing_weights"
                continue
            self.a1_classical[key] = joblib.load(wpath)
            self.a1_classical_status[key] = "loaded"

    def predict_leafgate(self, pil_img: Image.Image) -> dict[str, Any]:
        """Run the Bonus Option 1 LeafGate-EfficientNet model and return prediction + Color-Prior Gate map."""
        bonus_cfg = self.config.get("proposed_bonus", {})
        dname = bonus_cfg.get("display_name", "LeafGate-EfficientNet (Bonus Option 1)")
        if self.leafgate_model is None:
            return {
                "status": "pending_colab_bonus_weights",
                "key": "leafgate_efficientnet",
                "name": dname,
                "member": bonus_cfg.get("member", "Group 10"),
                "stage": "Option 1 Bonus (Proposed Architecture)",
                "label": "Pending Colab Weights",
                "prob_diseased": 0.0,
                "confidence": 0.0,
                "inference_ms": 0.0,
                "weight_file": bonus_cfg.get("weight_file", "leafgate_efficientnet_best.pth"),
                "gate_overlay_image": None,
                "learned_alphas": {},
            }

        t0 = time.perf_counter()
        tensor = self.leafgate_transform(pil_img).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits, aux = self.leafgate_model(tensor, return_aux=True)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        prob_diseased = float(probs[1])
        pred_idx = int(prob_diseased >= 0.5)
        gate_overlay = _render_gate_overlay(pil_img, aux["g3"]) if aux.get("g3") is not None else None
        del tensor, logits

        return {
            "status": "ok",
            "key": "leafgate_efficientnet",
            "name": dname,
            "member": bonus_cfg.get("member", "Group 10"),
            "stage": "Option 1 Bonus (Proposed Architecture)",
            "label": self.class_names[pred_idx],
            "prob_diseased": prob_diseased,
            "confidence": float(probs[pred_idx]),
            "inference_ms": dt_ms,
            "weight_file": self.leafgate_weight_file,
            "gate_overlay_image": gate_overlay,
            "learned_alphas": {
                "alpha_s3": round(float(aux.get("alpha_s3", 0.0)), 4),
                "alpha_s5": round(float(aux.get("alpha_s5", 0.0)), 4),
            },
        }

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

        # Always compute A2 models (while keeping embeddings for Option 2)
        for key, spec in cls_cfg["a2_models"].items():
            if key not in self.a2_models:
                continue
            t0 = time.perf_counter()
            tensor = self.a2_transforms[key](pil_img).unsqueeze(0).to(self.device)
            model = self.a2_models[key]
            with torch.inference_mode():
                emb = extract_pooled_features(key, model, tensor)
                logits = get_head_module(key, model)(emb)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                emb_np = emb.squeeze(0).cpu().numpy().astype(np.float32)
            del tensor, emb, logits
            dt_ms = (time.perf_counter() - t0) * 1000.0
            prob_diseased = float(probs[1])
            pred_idx = int(prob_diseased >= 0.5)
            conf = float(probs[pred_idx])
            a2_probs[key] = prob_diseased
            deep_embeddings[key] = emb_np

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
                    "weight_file": self.a2_weight_files[key],
                })

        # A1 Scratch CNNs
        for key, spec in cls_cfg["a1_cnn_models"].items():
            if key not in self.a1_cnns:
                continue
            if selected_models is not None and key not in selected_models:
                continue
            t0 = time.perf_counter()
            tensor = self.a1_cnn_transform(pil_img).unsqueeze(0).to(self.device)
            with torch.inference_mode():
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
                "weight_file": spec["weight_file"],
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
                "weight_file": spec["weight_file"],
            })

        return {
            "predictions": results,
            "a2_probs": a2_probs,
            "deep_embeddings": deep_embeddings,
        }
