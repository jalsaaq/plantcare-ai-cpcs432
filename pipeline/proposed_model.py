"""LeafGate-EfficientNet: Domain-Specific Internal Architectural Modification of EfficientNetB0.

CPCS-432 Final Project Bonus Research Contribution (Option 1 — Modify a Well-Known Model).

Three architectural modules are injected directly into EfficientNetB0's internal forward pass:
  - Module A (ColorPriorLesionGate): Differentiable agronomic color-prior branch computed directly
    from RGB input (Excess Green, Red-Green Necrotic Index, Chlorotic Yellowing Index, and
    Chromatic Saturation) passed through a lightweight 3x3 convolutional gate and injected
    multiplicatively via a learnable residual scaling factor (1 + alpha * G) at intermediate
    feature stages blocks[3] (28x28, 40 ch) and blocks[5] (14x14, 112 ch).
  - Module B (CBAM): Convolutional Block Attention Modules (Channel + Spatial Attention) inserted
    immediately after the gated blocks[3] and blocks[5] feature maps to amplify fine lesion
    textures and suppress outdoor soil, glare, and hand background clutter.
  - Module C (MultiScaleLesionHead): Multi-scale adaptive Avg+Max pooling fusion joining mid-level
    high-resolution lesion features (stage 3 @ 28x28 and stage 5 @ 14x14) with final semantic
    features (stage 8 @ 7x7) via LayerNorm + SiLU projection and Dropout before classification.

All 4 controlled ablation variants share the exact same class and backbone split:
  1. vanilla_efficientnet_b0   (use_color_gate=False, use_cbam=False, use_multiscale_head=False)
  2. efficientnet_b0_cbam      (use_color_gate=False, use_cbam=True,  use_multiscale_head=False)
  3. efficientnet_b0_colorgate (use_color_gate=True,  use_cbam=False, use_multiscale_head=False)
  4. leafgate_efficientnet     (use_color_gate=True,  use_cbam=True,  use_multiscale_head=True)
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ColorPriorLesionGate(nn.Module):
    """Differentiable RGB agronomic color-prior spatial lesion gate.

    Computes four domain-specific chromatic maps directly from un-normalized RGB input:
      1. Excess Green (ExG)          = 2G - R - B        (healthy chlorophyll indicator)
      2. Red-Green Necrotic (RGNI)   = R - G             (brown necrotic lesion contrast)
      3. Chlorotic Yellowing (CYI)   = 0.5*(R + G) - B   (yellow chlorosis contrast)
      4. Chromatic Saturation (SAT)  = max(RGB)-min(RGB) (suppresses neutral soil/white glare)

    A compact 3x3 convolutional encoder transforms these 4 priors into stage-aligned spatial
    gates G_s in (0, 1) that modulate intermediate feature maps via:
        F_tilde = F * (1 + alpha_s * G_s)
    """

    def __init__(self, hidden_ch: int = 16, init_alpha: float = 0.15) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        # Shared lightweight convolutional prior extractor (224 -> 56)
        self.stem = nn.Sequential(
            nn.Conv2d(4, hidden_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.SiLU(inplace=True),
        )
        # Stage-specific spatial gate heads (stage 3 @ 28x28, stage 5 @ 14x14)
        self.gate_s3 = nn.Sequential(
            nn.Conv2d(hidden_ch, 1, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )
        self.gate_s5 = nn.Sequential(
            nn.Conv2d(hidden_ch, 1, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )

        # Learnable residual scaling factors per injected stage
        self.alpha_s3 = nn.Parameter(torch.tensor(float(init_alpha)))
        self.alpha_s5 = nn.Parameter(torch.tensor(float(init_alpha)))

    def compute_color_priors(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Convert ImageNet-normalized tensor to 4-channel agronomic color-prior tensor."""
        rgb = torch.clamp(x_norm * self.std + self.mean, 0.0, 1.0)
        r = rgb[:, 0:1, :, :]
        g = rgb[:, 1:2, :, :]
        b = rgb[:, 2:3, :, :]

        exg = 2.0 * g - r - b
        rgni = r - g
        cyi = 0.5 * (r + g) - b
        sat = torch.amax(rgb, dim=1, keepdim=True) - torch.amin(rgb, dim=1, keepdim=True)
        return torch.cat([exg, rgni, cyi, sat], dim=1)

    def forward(
        self,
        x_norm: torch.Tensor,
        size_s3: tuple[int, int],
        size_s5: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Produce spatial lesion gates aligned to stage 3 and stage 5 feature maps."""
        priors = self.compute_color_priors(x_norm)
        feat = self.stem(priors)
        f3 = F.adaptive_avg_pool2d(feat, size_s3)
        f5 = F.adaptive_avg_pool2d(feat, size_s5)
        g3 = self.gate_s3(f3)
        g5 = self.gate_s5(f5)
        return g3, g5

    def modulate_s3(self, feat: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return feat * (1.0 + self.alpha_s3 * gate)

    def modulate_s5(self, feat: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return feat * (1.0 + self.alpha_s5 * gate)


class ChannelAttention(nn.Module):
    """CBAM Channel Attention using shared bottleneck MLP over AvgPool and MaxPool descriptors."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        # Mild positive bias initialization preserves pretrained feature scales at epoch 0
        nn.init.normal_(self.fc2.weight, std=0.01)
        nn.init.constant_(self.fc2.bias, 1.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc2(self.act(self.fc1(F.adaptive_avg_pool2d(x, 1))))
        max_out = self.fc2(self.act(self.fc1(F.adaptive_max_pool2d(x, 1))))
        scale = torch.sigmoid(avg_out + max_out)
        return x * scale


class SpatialAttention(nn.Module):
    """CBAM Spatial Attention using 7x7 convolution over channel-wise avg and max maps."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=pad, bias=True)
        nn.init.normal_(self.conv.weight, std=0.01)
        nn.init.constant_(self.conv.bias, 1.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        spatial_in = torch.cat([avg_map, max_map], dim=1)
        scale = torch.sigmoid(self.conv(spatial_in))
        return x * scale


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module (Channel Attention -> Spatial Attention)."""

    def __init__(self, channels: int, reduction: int = 8, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel_att = ChannelAttention(channels, reduction=reduction)
        self.spatial_att = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


class MultiScaleLesionHead(nn.Module):
    """Multi-scale feature fusion head joining mid-level lesion maps with final semantics.

    Uses combined AvgPool + MaxPool at mid-level stages (stage 3 @ 28x28 and stage 5 @ 14x14)
    so sparse tiny necrotic specks (~44x43 px in full-res photos) survive global pooling,
    then projects and concatenates with stage 8 (7x7) semantic descriptors.
    """

    def __init__(
        self,
        ch_s3: int = 40,
        ch_s5: int = 112,
        ch_s8: int = 1280,
        proj_s3: int = 64,
        proj_s5: int = 128,
        proj_s8: int = 256,
        dropout: float = 0.4,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.proj3 = nn.Sequential(
            nn.Linear(ch_s3, proj_s3),
            nn.LayerNorm(proj_s3),
            nn.SiLU(inplace=True),
        )
        self.proj5 = nn.Sequential(
            nn.Linear(ch_s5, proj_s5),
            nn.LayerNorm(proj_s5),
            nn.SiLU(inplace=True),
        )
        self.proj8 = nn.Sequential(
            nn.Linear(ch_s8, proj_s8),
            nn.LayerNorm(proj_s8),
            nn.SiLU(inplace=True),
        )
        fused_dim = proj_s3 + proj_s5 + proj_s8
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(fused_dim, num_classes)

    def forward(self, f3: torch.Tensor, f5: torch.Tensor, f8: torch.Tensor) -> torch.Tensor:
        v3 = 0.5 * (
            F.adaptive_avg_pool2d(f3, 1).flatten(1)
            + F.adaptive_max_pool2d(f3, 1).flatten(1)
        )
        v5 = 0.5 * (
            F.adaptive_avg_pool2d(f5, 1).flatten(1)
            + F.adaptive_max_pool2d(f5, 1).flatten(1)
        )
        v8 = F.adaptive_avg_pool2d(f8, 1).flatten(1)

        z = torch.cat([self.proj3(v3), self.proj5(v5), self.proj8(v8)], dim=1)
        return self.classifier(self.dropout(z))


class LabelSmoothedFocalLoss(nn.Module):
    """Label-Smoothed Focal Cross-Entropy Loss for noisy real-world leaf classification.

    Combines label smoothing (epsilon) with focal weighting (1 - p_t)^gamma to down-weight
    easy samples and concentrate gradient updates on subtle early lesions and cluttered edges.
    """

    def __init__(self, gamma: float = 1.5, label_smoothing: float = 0.05) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, self.label_smoothing / num_classes)
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing + self.label_smoothing / num_classes)

        focal_weight = (1.0 - probs).pow(self.gamma)
        loss = -(smooth_targets * focal_weight * log_probs).sum(dim=-1)
        return loss.mean()


class LeafGateEfficientNet(nn.Module):
    """Modified EfficientNetB0 with Color-Prior Lesion Gate, CBAM, and Multi-Scale Head.

    Directly partitions EfficientNetB0.features into explicit internal stages so that
    ablation variants (Vanilla, +CBAM, +ColorGate, Full LeafGate-EfficientNet) execute
    with identical backbone topology and strictly controlled architectural differences.
    """

    VARIANT_CONFIGS: dict[str, dict[str, Any]] = {
        "vanilla_efficientnet_b0": {
            "display_name": "Vanilla EfficientNetB0 (Baseline)",
            "use_color_gate": False,
            "use_cbam": False,
            "use_multiscale_head": False,
        },
        "efficientnet_b0_cbam": {
            "display_name": "EfficientNetB0 + CBAM",
            "use_color_gate": False,
            "use_cbam": True,
            "use_multiscale_head": False,
        },
        "efficientnet_b0_colorgate": {
            "display_name": "EfficientNetB0 + Color-Prior Gate",
            "use_color_gate": True,
            "use_cbam": False,
            "use_multiscale_head": False,
        },
        "leafgate_efficientnet": {
            "display_name": "LeafGate-EfficientNet (Full Proposed)",
            "use_color_gate": True,
            "use_cbam": True,
            "use_multiscale_head": True,
        },
    }

    def __init__(
        self,
        num_classes: int = 2,
        dropout: float = 0.4,
        pretrained: bool = True,
        use_color_gate: bool = True,
        use_cbam: bool = True,
        use_multiscale_head: bool = True,
        init_alpha: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dropout = dropout
        self.use_color_gate = use_color_gate
        self.use_cbam = use_cbam
        self.use_multiscale_head = use_multiscale_head

        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        base = models.efficientnet_b0(weights=weights)
        feats = base.features

        # Explicit internal partitioning of EfficientNetB0 stages:
        #   stem_to_s3: features[0..3] -> (B, 40, 28, 28)
        #   s4_to_s5:   features[4..5] -> (B, 112, 14, 14)
        #   s6_to_s8:   features[6..8] -> (B, 1280, 7, 7)
        self.stage0_3 = nn.Sequential(feats[0], feats[1], feats[2], feats[3])
        self.stage4_5 = nn.Sequential(feats[4], feats[5])
        self.stage6_7 = nn.Sequential(feats[6], feats[7])
        self.stage8 = feats[8]  # Final Conv1x1+BN+SiLU (target layer for Grad-CAM)

        # Module A: Differentiable Color-Prior Spatial Lesion Gate
        self.color_gate = ColorPriorLesionGate(hidden_ch=16, init_alpha=init_alpha) if use_color_gate else None

        # Module B: CBAM Dual Attention after gated stages 3 (40 ch) and 5 (112 ch)
        self.cbam_s3 = CBAMBlock(channels=40, reduction=4, kernel_size=7) if use_cbam else None
        self.cbam_s5 = CBAMBlock(channels=112, reduction=8, kernel_size=7) if use_cbam else None

        # Module C: Multi-Scale Feature Fusion Head vs. standard global avgpool head
        if use_multiscale_head:
            self.ms_head: nn.Module | None = MultiScaleLesionHead(
                ch_s3=40,
                ch_s5=112,
                ch_s8=1280,
                proj_s3=64,
                proj_s5=128,
                proj_s8=256,
                dropout=dropout,
                num_classes=num_classes,
            )
            self.std_head: nn.Module | None = None
        else:
            self.ms_head = None
            self.std_head = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(1280, num_classes),
            )

        self.last_gate_maps: dict[str, torch.Tensor] = {}

    @classmethod
    def from_variant(
        cls,
        variant: str = "leafgate_efficientnet",
        num_classes: int = 2,
        dropout: float = 0.4,
        pretrained: bool = True,
    ) -> "LeafGateEfficientNet":
        if variant not in cls.VARIANT_CONFIGS:
            raise ValueError(f"Unknown variant '{variant}'. Choose from {list(cls.VARIANT_CONFIGS.keys())}")
        cfg = cls.VARIANT_CONFIGS[variant]
        return cls(
            num_classes=num_classes,
            dropout=dropout,
            pretrained=pretrained,
            use_color_gate=cfg["use_color_gate"],
            use_cbam=cfg["use_cbam"],
            use_multiscale_head=cfg["use_multiscale_head"],
        )

    def configure_trainable_layers(self, freeze_early_stem: bool = True) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Return (backbone_params, novel_module_params) for differential learning-rate fine-tuning.

        Keeps early ImageNet edge filters (features[0..2]) frozen for stability on 870 dev images,
        while unfreezing block 3 through stage 8 alongside all proposed architectural modules.
        """
        for p in self.parameters():
            p.requires_grad = True

        if freeze_early_stem:
            # Freeze features[0], features[1], features[2]; keep features[3] (index 3 in stage0_3) trainable
            for idx in (0, 1, 2):
                for p in self.stage0_3[idx].parameters():
                    p.requires_grad = False

        novel_modules: list[nn.Module] = []
        for mod in (self.color_gate, self.cbam_s3, self.cbam_s5, self.ms_head, self.std_head):
            if mod is not None:
                novel_modules.append(mod)
        novel_ids = {id(p) for mod in novel_modules for p in mod.parameters()}

        backbone_params = [p for p in self.parameters() if p.requires_grad and id(p) not in novel_ids]
        novel_params = [p for p in self.parameters() if p.requires_grad and id(p) in novel_ids]
        return backbone_params, novel_params

    def get_gradcam_target_layer(self) -> nn.Module:
        """Final convolutional stage (1280 ch @ 7x7) for apples-to-apples Grad-CAM comparison."""
        return self.stage8

    def forward(self, x: torch.Tensor, return_aux: bool = False) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        # Stage 0..3 -> (B, 40, 28, 28)
        f3 = self.stage0_3(x)

        g3 = g5 = None
        if self.color_gate is not None:
            size_s3 = (f3.shape[2], f3.shape[3])
            size_s5 = (max(1, math.ceil(size_s3[0] / 2)), max(1, math.ceil(size_s3[1] / 2)))
            g3, g5 = self.color_gate(x, size_s3=size_s3, size_s5=size_s5)
            f3 = self.color_gate.modulate_s3(f3, g3)

        if self.cbam_s3 is not None:
            f3 = self.cbam_s3(f3)

        # Stage 4..5 -> (B, 112, 14, 14)
        f5 = self.stage4_5(f3)
        if self.color_gate is not None and g5 is not None:
            if g5.shape[2:] != f5.shape[2:]:
                g5 = F.interpolate(g5, size=f5.shape[2:], mode="bilinear", align_corners=False)
            f5 = self.color_gate.modulate_s5(f5, g5)

        if self.cbam_s5 is not None:
            f5 = self.cbam_s5(f5)

        # Stage 6..8 -> (B, 1280, 7, 7)
        f7 = self.stage6_7(f5)
        f8 = self.stage8(f7)

        if self.ms_head is not None:
            logits = self.ms_head(f3, f5, f8)
        else:
            assert self.std_head is not None
            pooled = F.adaptive_avg_pool2d(f8, 1).flatten(1)
            logits = self.std_head(pooled)

        if return_aux:
            aux: dict[str, Any] = {
                "g3": g3.detach() if g3 is not None else None,
                "g5": g5.detach() if g5 is not None else None,
                "alpha_s3": float(self.color_gate.alpha_s3.detach().item()) if self.color_gate is not None else 0.0,
                "alpha_s5": float(self.color_gate.alpha_s5.detach().item()) if self.color_gate is not None else 0.0,
            }
            return logits, aux
        return logits


def count_model_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def estimate_model_flops(model: nn.Module, input_size: tuple[int, int, int, int] = (1, 3, 224, 224)) -> int:
    """Analytical MACs/FLOPs counter via forward hooks on Conv2d and Linear layers (zero extra deps)."""
    total_flops = 0
    handles: list[Any] = []

    def conv_hook(mod: nn.Conv2d, _inp: Any, out: torch.Tensor) -> None:
        nonlocal total_flops
        batch, out_c, out_h, out_w = out.shape
        kh, kw = mod.kernel_size
        in_c = mod.in_channels // mod.groups
        macs = batch * out_c * out_h * out_w * in_c * kh * kw
        total_flops += 2 * macs  # 1 MAC = 2 FLOPs (mul + add)

    def linear_hook(mod: nn.Linear, _inp: Any, out: torch.Tensor) -> None:
        nonlocal total_flops
        batch = out.shape[0]
        total_flops += 2 * batch * mod.in_features * mod.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    dummy = torch.randn(*input_size, device=device)
    with torch.inference_mode():
        model(dummy)
    for h in handles:
        h.remove()
    if was_training:
        model.train()
    return int(total_flops)


def load_leafgate_checkpoint(ckpt_path: str | Any, device: torch.device | None = None) -> tuple[LeafGateEfficientNet, dict[str, Any]]:
    """Load a saved LeafGateEfficientNet checkpoint cleanly onto CPU/CUDA."""
    dev = device if device is not None else torch.device("cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    variant = meta.get("variant", "leafgate_efficientnet")
    model = LeafGateEfficientNet.from_variant(
        variant=variant,
        num_classes=int(meta.get("num_classes", 2)),
        dropout=float(meta.get("dropout", 0.4)),
        pretrained=False,
    )
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, meta
