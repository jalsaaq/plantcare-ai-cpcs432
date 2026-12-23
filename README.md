# PlantCare AI — Tomato Leaf Disease Classification, Detection, and Segmentation

[![Live App](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?logo=streamlit&logoColor=white)](https://jalsaaq-plantcare-ai-cpcs432-app-4vrbhb.streamlit.app)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.6+](https://img.shields.io/badge/PyTorch-2.6%2B%20CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2D6A4F.svg)](LICENSE)

**CPCS-432 Artificial Intelligence (II) · Group 10 · FCIT, King Abdulaziz University**  
**Instructor:** Dr. Arwa Basbrain

- **Live Web Application:** https://jalsaaq-plantcare-ai-cpcs432-app-4vrbhb.streamlit.app
- **GitHub Repository:** https://github.com/jalsaaq/plantcare-ai-cpcs432
- **Topics:** `python` · `pytorch` · `computer-vision` · `streamlit` · `plant-disease-detection` · `grad-cam` · `yolov8` · `efficientnet` · `semantic-segmentation` · `deep-learning`

## Group 10 Members

| Member | Student ID | Section | Assignment 1 Models | Assignment 2 Models |
|---|---|---|---|---|
| **Jana Faisal Alsaaq** *(Team Leader)* | 2307616 | EAR | HOG & ORB + Scratch CNN (Potato) | ResNet50, RetinaNet (ResNet50-FPN v2), FCN (ResNet50) |
| **Aisha Abdulrahman Mughrbil** | 2307330 | EAR | LBP & SIFT + Scratch CNN (Potato) | DenseNet121, SSD300 (VGG16), FPN (ResNet34) |
| **Renad Hassan Almadani** | 2206593 | EAR | HOG & ORB + Scratch CNN (Tomato) | EfficientNetB0, Faster R-CNN (ResNet50-FPN), DeepLabV3+ (ResNet50) |
| **Layal Reda Mazi** | 2305855 | FAR | LBP & Gabor + Scratch CNN (Tomato) | MobileNetV2, YOLOv8n, U-Net (ResNet34) |

## Research Contributions & Verified Benchmarks

PlantCare AI consolidates all four members' Assignment 1 and Assignment 2 pipelines behind a single `analyze(image)` Python package (`pipeline/`) and a 3-tab Streamlit web app (`app.py`), with two fully evaluated Part A contributions on identical shared splits (**870** development images across **5 stratified folds**, `seed=42`; **160** untouched held-out test images, zero test leakage). Every metric reported below is strictly tied to the committed JSON result artifacts (`bonus_ablation_results.json`, `option2_results.json`, and `verified_metrics.json`).

### 1. Option 1 — Internal Architectural Modification (`LeafGate-EfficientNet`)

Implemented in `pipeline/proposed_model.py` and `train_leafgate_bonus.py`, modifying `EfficientNetB0`'s internal stages (`blocks[3]` at 28×28 and `blocks[5]` at 14×14) under `LabelSmoothedFocalLoss(gamma=1.5, label_smoothing=0.05)` and `CosineAnnealingLR` (NVIDIA L4):
- **Module A (`ColorPriorLesionGate`):** Differentiable RGB agronomic indices (`ExG`, `RGNI`, `CYI`, `SAT`) through a 3×3 convolutional gate injected via `F * (1 + alpha * G)`.
- **Module B (`CBAMBlock`):** Channel + Spatial Attention after gated intermediate stages.
- **Module C (`MultiScaleLesionHead`):** Adaptive `Avg+Max` pooling joining 28×28, 14×14, and 7×7 descriptors (448-dim fused vector).

**Controlled 4-Variant Ablation Results** *(source: `bonus_ablation_results.json`, Mendeley Tomato, zero test leakage)*:

| Variant | Params | MFLOPs | CPU ms/img | 5-Fold CV Acc | Held-Out Test Acc | Test Macro F1 | Test ROC-AUC | Recall (D) | FN / FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Vanilla `EfficientNetB0` | 4,010,110 | 769.1 | 23.72 | 99.31% ± 0.48% | 94.38% | 0.9436 | 0.9886 | 100.0% | 0 / 9 |
| 2. **`EfficientNetB0 + CBAM`** | **4,014,420** | **769.3** | **23.05** | **99.20% ± 0.51%** | **96.25%** | **0.9624** | **0.9927** | **100.0%** | **0 / 6** |
| 3. `EfficientNetB0 + Color-Prior Gate` | 4,013,346 | 798.3 | 27.45 | 99.20% ± 0.87% | 90.62% | 0.9054 | 0.9948 | 100.0% | 0 / 15 |
| 4. `LeafGate-EfficientNet` (Full) | 4,361,912 | 799.2 | 27.56 | 99.31% ± 0.48% | 90.00% | 0.8990 | **0.9956** | 100.0% | 0 / 16 |

**Key Takeaway:** Inserting **CBAM** inside `EfficientNetB0` yields the highest held-out test generalization (**96.25%** accuracy, **0.9624** Macro F1, cutting false positives by **33.3%** from 9 to 6 with **0 false negatives** and **23.05 ms** CPU latency). Full `LeafGate-EfficientNet` preserves top 5-fold CV (**99.31% ± 0.48%**), achieves the highest held-out test ROC-AUC (**0.9956**), and maintains **100% disease recall (0 FN)**, while revealing an honest domain-shift trade-off: at threshold 0.50 the fixed chromatic prior triggers conservative false positives (**16 FP** vs. 9 for Vanilla; McNemar exact *p* = 0.0391) on sun-glared or naturally yellowing healthy test leaves.

### 2. Option 2 — Multi-Model Framework (`pipeline/fusion.py`, `train_option2_local.py`)

**5-Fold CV & Held-Out Test Ablation (Frozen ImageNet CPU Backbones)** *(source: `option2_results.json`)*:

| Method | 5-Fold CV Acc | Held-Out Test Acc | Test Macro F1 | CPU ms/img |
|---|---:|---:|---:|---:|
| Single: `EfficientNetB0` (224px) | 96.90% ± 0.77% | 89.38% | 0.8930 | 27.6 |
| Single: `ResNet50` (224px) | 95.29% ± 1.03% | 86.88% | 0.8679 | 61.9 |
| Single: `DenseNet121` (224px) | 95.17% ± 1.75% | 87.50% | 0.8745 | 68.4 |
| Single: `MobileNetV2` (128px) | 90.23% ± 3.35% | 80.62% | 0.8014 | 14.0 |
| Option 2a: Unweighted Average (4 A2 Models) | 97.24% ± 1.11% | 88.12% | 0.8805 | 173.1 |
| **Option 2a: Validation-Weighted Ensemble (4 A2)** | **97.13% ± 0.57%** | **90.00%** | **0.8994** | **173.1** |
| Option 2b: Handcrafted Only (`HOG + LBP`) | 73.10% ± 3.43% | 66.88% | 0.6677 | — |
| Option 2b: Deep Embeddings Only (4 A2 Backbones) | 96.78% ± 1.19% | 89.38% | 0.8934 | — |
| Option 2b: Feature Fusion (`HOG + LBP + 4 Deep`) | 96.55% ± 1.35% | 86.88% | 0.8673 | 182.1 |
| Option 2 Combined: Weighted Score + Feature Fusion | 97.24% ± 0.94% | 88.75% | 0.8866 | 182.1 |

*(OOF SLSQP ensemble weights from `weights/option2_ensemble_config.json`: EfficientNetB0 = `0.8502`, ResNet50 = `0.1441`, DenseNet121 = `0.0056`, MobileNetV2 = `0.0000`.)*

### 3. Verified Assignment 2 GPU Benchmarks *(source: `verified_metrics.json`)*

- **Classification (Mendeley Tomato, 160 test):** `EfficientNetB0` (**95.63%** test acc, F1 **0.9562**, CV 96.78% ± 0.66%), `DenseNet121` (91.87% acc, F1 0.9231), `ResNet50` (87.50% acc, F1 0.8824), `MobileNetV2` (83.10% acc, F1 0.8540).
- **Object Detection (PlantSeg Tomato, 133 test, 7 diseases):** `Faster R-CNN ResNet50-FPN` (**0.2443** mAP@50, 0.1135 mAP@50-95), `YOLOv8n` *(live on Cloud)* (0.2280 mAP@50, **0.1240** mAP@50-95), `RetinaNet ResNet50-FPN v2` (0.1699 mAP@50), `SSD300 VGG16` (0.1015 mAP@50).
- **Binary Lesion Segmentation (PlantSeg Tomato, 133 test):** `DeepLabV3+ ResNet50` (**0.5191** per-image IoU, **0.6507** Dice, 89.34% pixel acc; agg IoU 0.5401 / Dice 0.7014), `U-Net ResNet34` (0.5060 per-image IoU, 0.6360 Dice; agg IoU **0.5420** / Dice **0.7030**), `FCN ResNet50` (0.4613 IoU, 0.5873 Dice), `FPN ResNet34` (0.4190 IoU, 0.5515 Dice).

## Script, Module, and Weight File Mapping

| Script / Pipeline Module | Role | Exact Weight File(s) Saved or Loaded |
|---|---|---|
| `train_leafgate_bonus.py` → `pipeline/proposed_model.py`, `pipeline/classify.py` | Bonus Option 1 ablation training & live inference | `weights/leafgate_efficientnet_best.pth`, `weights/vanilla_efficientnet_b0_ablation.pth`, `bonus_ablation_results.json` |
| `train_option2_local.py` → `pipeline/classify.py`, `pipeline/fusion.py` | A1 Tomato baselines, A2 classification heads & Option 2 fusion | `weights/cls_{efficientnet_b0,densenet121,resnet50,mobilenet_v2}.pth`, `weights/a1_cnn_{no,with}_dropout.pth`, `weights/classical_{hog_ann,hog_svm,lbp_svm,lbp_knn,gabor_svm}.joblib`, `weights/option2_ensemble_config.json`, `weights/option2_feature_fusion.joblib` |
| `colab_train_export_all_weights.ipynb` → `pipeline/detect.py` | PlantSeg object detectors (lazy-loaded; YOLOv8n bundled, heavy `.pth` auto drop-in) | `weights/det_yolov8n.pt` *(live, 6.2 MB)*; optional drop-in: `det_faster_rcnn.pth`, `det_retinanet.pth`, `det_ssd300.pth` (or `<Member>_A2_<Model>.pth`) |
| `colab_train_export_all_weights.ipynb` → `pipeline/segment.py` | PlantSeg binary lesion segmenters (lazy auto drop-in with single-model RAM eviction) | Optional drop-in: `seg_unet_resnet34.pth` (`unet_best.pt`), `seg_deeplabv3plus_resnet50.pth`, `seg_fcn_resnet50.pth`, `seg_fpn_resnet34.pth` (or `<Member>_A2_<Model>.pth`) |
| `pipeline/gradcam.py` | Thread-safe side-by-side Vanilla vs. `LeafGate-EfficientNet` Grad-CAM | Uses loaded `vanilla_efficientnet_b0_ablation.pth` (or `cls_efficientnet_b0.pth`) and `leafgate_efficientnet_best.pth` |
| `pipeline/unified.py` & `app.py` | Single `analyze(image)` entry point & 3-tab Streamlit UI (`@st.cache_resource`) | Loads `config.yaml`, `verified_metrics.json`, `option2_results.json`, and `bonus_ablation_results.json` |

## Quickstart: 1-Command Local Run

**macOS / Linux:**
```bash
git clone https://github.com/jalsaaq/plantcare-ai-cpcs432.git && cd plantcare-ai-cpcs432 && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && streamlit run app.py
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/jalsaaq/plantcare-ai-cpcs432.git; Set-Location plantcare-ai-cpcs432; python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt; streamlit run app.py
```

### Docker, Dev Container & CPU Execution Notes

- **CPU-First Defaults:** `requirements.txt` pins PyTorch's CPU wheel index (`--extra-index-url https://download.pytorch.org/whl/cpu`), so the entire app runs cleanly on CPU-only laptops, Docker containers, and Streamlit Cloud without CUDA drivers.
- **Run with Docker (CPU):**
  ```bash
  docker run --rm -p 8501:8501 -v "$PWD":/app -w /app python:3.11-slim \
    bash -c "apt-get update && apt-get install -y libgl1 libglib2.0-0 && pip install --no-cache-dir -r requirements.txt && streamlit run app.py --server.address=0.0.0.0"
  ```
- **Dev Container / GitHub Codespaces:** Open the repo directly in VS Code Dev Containers or Codespaces—`.devcontainer/devcontainer.json` installs `packages.txt` (`libgl1`, `libglib2.0-0`) and `requirements.txt` and forwards port `8501` automatically.
- **Lazy Loading & Optional Heavy PlantSeg Weights:** `app.py` caches `PlantCarePipeline` via `@st.cache_resource`, and `pipeline/detect.py` + `pipeline/segment.py` lazy-load detectors/segmenters on demand (evicting previous heavy models to stay within low-RAM limits). Lightweight checkpoints (`leafgate_efficientnet_best.pth`, `vanilla_efficientnet_b0_ablation.pth`, `det_yolov8n.pt`, A1/A2 classifiers, and Option 2 fusion) are bundled in `weights/`. Heavy 93–166 MB PlantSeg `.pth` checkpoints are excluded from Git; when absent, the UI displays an explicit fallback notice (and optional HSV color preview). Drop any trained PlantSeg `.pth` file into `weights/` locally (plus `pip install segmentation-models-pytorch` for U-Net/DeepLabV3+/FPN) to enable live trained inference automatically.

## License & Educational Disclaimer

Released under the [MIT License](LICENSE). PlantCare AI was created strictly for academic coursework (CPCS-432, King Abdulaziz University). Outputs are for educational demonstration and research only, not commercial agricultural diagnosis or treatment decisions.
