"""Shared preprocessing, image validation, and handcrafted feature extraction."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image, UnidentifiedImageError
from skimage.feature import hog, local_binary_pattern
import torch
from torchvision import transforms

# Keep PyTorch's CPU memory arenas small (important on 1 GB hosts such as Streamlit Cloud).
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass  # already initialised in this process

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Fixed Gabor filter bank matching Layal's Assignment 1 setup (3 wavelengths x 4 orientations).
_GABOR_KERNELS: list[np.ndarray] | None = None


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(json_path: str | Path) -> dict[str, Any] | list[Any]:
    """Load JSON file if it exists, otherwise return an empty dict."""
    p = Path(json_path)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def get_device() -> torch.device:
    """Return CUDA device when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def validate_uploaded_image(
    file_data: bytes | io.BytesIO,
    filename: str = "upload.jpg",
    max_mb: float = 10.0,
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp"),
) -> tuple[Image.Image | None, str | None]:
    """Validate uploaded file extension, byte size, and image integrity.

    Returns (rgb_pil_image, None) on success or (None, error_message) on failure.
    """
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in [e.lower() for e in allowed_extensions]:
        allowed_str = ", ".join(allowed_extensions)
        return None, f"Unsupported file type '{ext or 'unknown'}'. Allowed types: {allowed_str}."

    raw = file_data.getvalue() if isinstance(file_data, io.BytesIO) else bytes(file_data)
    if len(raw) == 0:
        return None, "Uploaded file is empty."

    size_mb = len(raw) / (1024.0 * 1024.0)
    if size_mb > max_mb:
        return None, f"File size ({size_mb:.2f} MB) exceeds the {max_mb:.0f} MB limit."

    try:
        with Image.open(io.BytesIO(raw)) as probe:
            probe.verify()
        return open_image_bounded(io.BytesIO(raw), max_side=1024), None
    except (UnidentifiedImageError, OSError, ValueError):
        return None, "Could not decode image file. Please upload a valid JPG, PNG, or WEBP leaf photo."


def open_image_bounded(source: str | Path | io.BytesIO, max_side: int = 1024) -> Image.Image:
    """Open an image file or buffer without decoding huge multi-megapixel bitmaps into RAM."""
    with Image.open(source) as img:
        if img.width < 16 or img.height < 16:
            raise ValueError(f"Image resolution ({img.width}x{img.height}) is too small.")
        if max(img.size) > max_side and getattr(img, "format", None) == "JPEG":
            img.draft("RGB", (max_side, max_side))
        rgb = img.convert("RGB")
    return limit_image_size(rgb, max_side=max_side)


def limit_image_size(img: Image.Image, max_side: int = 1024) -> Image.Image:
    """Downscale very large photos (e.g. 12 MP phone shots) before analysis.

    Every model resizes to 64-640 px anyway, so this keeps results the same while
    avoiding several 30+ MB full-resolution copies in memory.
    """
    longest = max(img.size)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    new_size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def get_cls_transform(input_size: int) -> transforms.Compose:
    """Standard ImageNet normalization transform used across A2 classification models."""
    return transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_seg_transform(input_size: int) -> transforms.Compose:
    """ImageNet normalization transform for segmentation models."""
    return transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _pil_to_gray_128(pil_img: Image.Image) -> np.ndarray:
    """Convert PIL RGB image to 128x128 uint8 grayscale array."""
    rgb = np.asarray(pil_img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)


def extract_hog(pil_img: Image.Image) -> np.ndarray:
    """Extract 1,764-dim HOG descriptor matching Assignment 1 setup (128x128)."""
    gray = _pil_to_gray_128(pil_img)
    feat = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return feat.astype(np.float32)


def extract_lbp(pil_img: Image.Image) -> np.ndarray:
    """Extract 160-dim 4x4 spatial grid uniform LBP histogram (P=8, R=1)."""
    gray = _pil_to_gray_128(pil_img)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hists = []
    step = 32  # 128 / 4 = 32 px cells
    for r in range(4):
        for c in range(4):
            patch = lbp[r * step:(r + 1) * step, c * step:(c + 1) * step]
            hist, _ = np.histogram(patch.ravel(), bins=10, range=(0, 10), density=False)
            hist = hist.astype(np.float32)
            s = hist.sum()
            if s > 0:
                hist /= s
            hists.append(hist)
    return np.concatenate(hists, axis=0).astype(np.float32)


def _get_gabor_kernels() -> list[np.ndarray]:
    """Build 12 Gabor kernels (3 wavelengths x 4 orientations)."""
    global _GABOR_KERNELS
    if _GABOR_KERNELS is None:
        kernels = []
        for lam in (4.0, 8.0, 16.0):
            for theta in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0):
                k = cv2.getGaborKernel((15, 15), sigma=3.0, theta=theta, lambd=lam, gamma=0.5, psi=0.0)
                kernels.append(k)
        _GABOR_KERNELS = kernels
    return _GABOR_KERNELS


def extract_gabor(pil_img: Image.Image) -> np.ndarray:
    """Extract 24-dim Gabor mean + std response vector matching Assignment 1."""
    gray = _pil_to_gray_128(pil_img).astype(np.float32) / 255.0
    feats = []
    for k in _get_gabor_kernels():
        resp = cv2.filter2D(gray, cv2.CV_32F, k)
        feats.append(float(resp.mean()))
        feats.append(float(resp.std()))
    return np.array(feats, dtype=np.float32)


def extract_hog_lbp(pil_img: Image.Image) -> np.ndarray:
    """Concatenate HOG (1,764) and LBP (160) into a 1,924-dim handcrafted vector."""
    return np.concatenate([extract_hog(pil_img), extract_lbp(pil_img)], axis=0)
