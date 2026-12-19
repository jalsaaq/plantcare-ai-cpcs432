# PlantCare AI — Tomato Leaf Disease Classification, Detection, and Segmentation

**CPCS-432 Artificial Intelligence (II) · Group 10 · FCIT, King Abdulaziz University**  
**Instructor:** Dr. Arwa Basbrain

- **Live Web Application:** https://jalsaaq-plantcare-ai-cpcs432-app-4vrbhb.streamlit.app
- **GitHub Repository:** https://github.com/jalsaaq/plantcare-ai-cpcs432

## Group 10 Members

| Member | Student ID | Section | Assignment 1 Models | Assignment 2 Models |
|---|---|---|---|---|
| **Jana Faisal Alsaaq** *(Team Leader)* | 2307616 | EAR | HOG & ORB + Scratch CNN (Potato) | ResNet50, RetinaNet (ResNet50-FPN v2), FCN (ResNet50) |
| **Aisha Abdulrahman Mughrbil** | 2307330 | EAR | LBP & SIFT + Scratch CNN (Potato) | DenseNet121, SSD300 (VGG16), FPN (ResNet34) |
| **Renad Hassan Almadani** | 2206593 | EAR | HOG & ORB + Scratch CNN (Tomato) | EfficientNetB0, Faster R-CNN (ResNet50-FPN), DeepLabV3+ (ResNet50) |
| **Layal Reda Mazi** | 2305855 | FAR | LBP & Gabor + Scratch CNN (Tomato) | MobileNetV2, YOLOv8n, U-Net (ResNet34) |

## Research Contributions

PlantCare AI consolidates all four members' Assignment 1 and Assignment 2 pipelines behind a single `analyze(image)` Python package (`pipeline/`) and a Streamlit web app (`app.py`), with two fully evaluated Part A contributions on identical shared splits (870 development images across 5 stratified folds, seed=42; 160 untouched held-out test images):

1. **Option 1 — Internal Architectural Modification (`LeafGate-EfficientNet`, `pipeline/proposed_model.py`, `train_leafgate_bonus.py`):**  
   Directly modifies `EfficientNetB0`'s internal stages (`blocks[3]` at 28×28 and `blocks[5]` at 14×14) with three lightweight modules trained under Label-Smoothed Focal Loss ($\gamma = 1.5, \varepsilon = 0.05$) and Cosine Annealing:
   - **Module A (`ColorPriorLesionGate`):** Differentiable RGB agronomic indices (`ExG`, `RGNI`, `CYI`, `SAT`) through a 3×3 convolutional gate injected via `F * (1 + alpha * G)`.
   - **Module B (`CBAMBlock`):** Channel + Spatial Attention after gated intermediate stages.
   - **Module C (`MultiScaleLesionHead`):** Adaptive `Avg+Max` pooling joining 28×28, 14×14, and 7×7 descriptors (448-dim fused vector).

   **Controlled 4-Variant Ablation Results (Mendeley Tomato, Zero Test Leakage):**

   | Variant | Params | MFLOPs | CPU ms/img | 5-Fold CV Acc | Held-Out Test Acc | Test Macro F1 | Recall (D) | FN / FP |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | 1. Vanilla `EfficientNetB0` | 4,010,110 | 769.1 | 23.72 | 99.31% ± 0.48% | 94.37% | 0.9436 | 100.0% | 0 / 9 |
   | 2. **`EfficientNetB0 + CBAM`** | **4,014,420** | **769.3** | **23.05** | **99.20% ± 0.51%** | **96.25%** | **0.9624** | **100.0%** | **0 / 6** |
   | 3. `EfficientNetB0 + Color-Prior Gate` | 4,013,346 | 798.3 | 27.45 | 99.20% ± 0.87% | 90.62% | 0.9054 | 100.0% | 0 / 15 |
   | 4. `LeafGate-EfficientNet` (Full) | 4,361,912 | 799.2 | 27.56 | 99.31% ± 0.48% | 90.00% | 0.8990 | 100.0% | 0 / 16 |

   **Key Takeaway:** Inserting **CBAM** inside `EfficientNetB0` yields our highest held-out test generalization (**96.25%** accuracy, **0.9624** Macro F1, cutting false positives by **33.3%** from 9 to 6 with **0 false negatives** and **23.05 ms** CPU latency). Full `LeafGate-EfficientNet` preserves top 5-fold CV (**99.31%**) and **100% disease recall (0 FN)**, while revealing an honest domain-shift trade-off: the fixed chromatic prior triggers conservative false positives (16 FP) on sun-glared or naturally yellowing healthy test leaves.

2. **Option 2 — Multi-Model Framework (`pipeline/fusion.py`, `train_option2_local.py`):**  
   Out-of-fold validation-weighted score ensemble (**97.13% ± 0.57%** 5-fold CV, **90.00%** test accuracy on frozen CPU backbones) and fold-safe `HOG + LBP + Deep` feature fusion.

## Script, Module, and Weight File Mapping

| Script / Pipeline Module | Role | Exact Weight File(s) Saved or Loaded |
|---|---|---|
| `train_leafgate_bonus.py` → `pipeline/proposed_model.py`, `pipeline/classify.py` | Bonus Option 1 ablation training & live inference | `weights/leafgate_efficientnet_best.pth`, `weights/vanilla_efficientnet_b0_ablation.pth`, `bonus_ablation_results.json` |
| `train_option2_local.py` → `pipeline/classify.py`, `pipeline/fusion.py` | A1 Tomato baselines, A2 classification heads & Option 2 fusion | `weights/cls_{efficientnet_b0,densenet121,resnet50,mobilenet_v2}.pth`, `weights/a1_cnn_{no,with}_dropout.pth`, `weights/classical_{hog_ann,hog_svm,lbp_svm,lbp_knn,gabor_svm}.joblib`, `weights/option2_ensemble_config.json`, `weights/option2_feature_fusion.joblib` |
| `colab_train_export_all_weights.ipynb` → `pipeline/detect.py` | PlantSeg object detectors (YOLOv8n live on Cloud; heavy `.pth` auto drop-in) | `weights/det_yolov8n.pt` *(live, 6.5 MB)*; optional drop-in: `det_faster_rcnn.pth`, `det_retinanet.pth`, `det_ssd300.pth` (or `<Member>_A2_<Model>.pth`) |
| `colab_train_export_all_weights.ipynb` → `pipeline/segment.py` | PlantSeg binary lesion segmenters (lazy auto drop-in) | Optional drop-in: `seg_unet_resnet34.pth` (`unet_best.pt`), `seg_deeplabv3plus_resnet50.pth`, `seg_fcn_resnet50.pth`, `seg_fpn_resnet34.pth` (or `<Member>_A2_<Model>.pth`) |
| `pipeline/gradcam.py` | Side-by-side Vanilla vs. `LeafGate-EfficientNet` Grad-CAM | Uses loaded `vanilla_efficientnet_b0_ablation.pth` (or `cls_efficientnet_b0.pth`) and `leafgate_efficientnet_best.pth` |
| `pipeline/unified.py` & `app.py` | Single `analyze(image)` entry point & 3-tab Streamlit UI | Loads configuration from `config.yaml`, metrics from `verified_metrics.json`, `option2_results.json`, and `bonus_ablation_results.json` |

## Local Setup & Running

```bash
pip install -r requirements.txt
streamlit run app.py
```

- **Cloud Memory Budget:** Lightweight trained checkpoints (`leafgate_efficientnet_best.pth`, `vanilla_efficientnet_b0_ablation.pth`, `det_yolov8n.pt`, A1/A2 classifiers, and Option 2 fusion) are included in GitHub (< 100 MB per file, safely under Streamlit Cloud's 1 GB RAM limit).
- **Local Heavy Drop-In:** Placing heavy 98–170 MB PlantSeg `.pth` checkpoints from the course Google Drive archive into `weights/` enables lazy on-demand inference automatically (install `segmentation-models-pytorch` for U-Net/DeepLabV3+/FPN).

## Educational Disclaimer

PlantCare AI was created strictly for academic coursework (CPCS-432, King Abdulaziz University). Outputs are for educational demonstration and research only, not commercial agricultural diagnosis or treatment decisions.
