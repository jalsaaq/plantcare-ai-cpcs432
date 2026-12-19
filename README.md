# PlantCare AI — Tomato Leaf Disease Classification, Detection, and Segmentation

**CPCS-432 Artificial Intelligence (II) · Group 10 (Section EAR) · FCIT, King Abdulaziz University**  
**Instructor:** Dr. Arwa Basbrain

- **Live Web App:** https://jalsaaq-plantcare-ai-cpcs432-app-4vrbhb.streamlit.app
- **GitHub Repository:** https://github.com/jalsaaq/plantcare-ai-cpcs432

## Group 10 Members

1. **Jana Faisal Alsaaq** (2307616, EAR — Team Leader)  
   - A1: HOG & ORB (Potato) | A2: ResNet50, RetinaNet (ResNet50-FPN v2), FCN (ResNet50)
2. **Aisha Abdulrahman Mughrbil** (2307330, EAR)  
   - A1: LBP & SIFT (Potato) | A2: DenseNet121, SSD300 (VGG16), FPN (ResNet34)
3. **Renad Hassan Almadani** (2206593, EAR)  
   - A1: HOG & ORB (Tomato) | A2: EfficientNetB0, Faster R-CNN (ResNet50-FPN), DeepLabV3+ (ResNet50)
4. **Layal Reda Mazi** (2305855, FAR)  
   - A1: LBP & Gabor (Tomato) | A2: MobileNetV2, YOLOv8n, U-Net (ResNet34)

## Project Overview & Dual Main Contributions

PlantCare AI unifies all four members' Assignment 1 and Assignment 2 models behind a single `analyze(image)` Python package (`pipeline/`) and a publicly hosted Streamlit web app (`app.py`), featuring **both** a genuine internal architectural modification (**Bonus Option 1**) and a multi-model fusion framework (**Option 2**):

- **Bonus Research Contribution (Option 1) — `LeafGate-EfficientNet` (`pipeline/proposed_model.py`):**
  Direct internal modification of `EfficientNetB0` adding only +352K parameters (+8.8%, 4.36M total):
  1. **Module A — Differentiable Color-Prior Spatial Lesion Gate (`ColorPriorLesionGate`):** Extracts 4 agronomic indices (`ExG`, `RGNI`, `CYI`, `SAT`) directly from RGB pixels, passes them through a lightweight 3×3 conv + sigmoid gate, and injects them multiplicatively via learnable residual scaling (`1 + alpha * G`) into intermediate stages `blocks[3]` (28×28) and `blocks[5]` (14×14).
  2. **Module B — Dual Attention (`CBAMBlock`):** Channel + Spatial Attention after gated stages 3 and 5 to highlight fine necrotic/chlorotic textures and suppress soil/glare/hand clutter.
  3. **Module C — Multi-Scale Lesion Fusion Head (`MultiScaleLesionHead`):** Joins mid-level `Avg+Max` descriptors (`28×28` + `14×14`) with final `7×7` semantics (`448`-dim projected vector + Dropout), trained with **Label-Smoothed Focal Loss** (`gamma=1.5`, `label_smoothing=0.05`) and Cosine Annealing.
- **Option 2 — Multi-Model Framework (`pipeline/fusion.py`):**
  Out-of-fold validation-weighted score ensemble (Option 2a: `97.13% ± 0.57%` 5-fold CV, `90.00%` test on frozen CPU backbones) + fold-safe HOG/LBP + deep embedding feature fusion (Option 2b).
- **Real PlantSeg Localization & Explainability:**
  Bundles Layal's real trained PlantSeg **YOLOv8n** (`weights/det_yolov8n.pt`, 6.5 MB) live on Streamlit Cloud, plus automatic lazy drop-in detection for heavy `.pth` PlantSeg checkpoints (`Faster R-CNN`, `RetinaNet`, `SSD300`, `U-Net`, `DeepLabV3+`, `FCN`, `FPN`) archived in Google Drive to keep every GitHub file strictly under 100 MB and Cloud peak RAM safely under 1 GB.

## Repository Structure

```text
PlantCare_Final_Project/
├── .streamlit/config.toml              # Theme & upload limits
├── app.py                              # Streamlit web app (3 tabs, side-by-side Grad-CAM, Ablation)
├── config.yaml                         # Paths, validation limits, and model registry
├── Colab_Bonus_And_Missing_Weights.ipynb  # 1-click Colab L4 GPU bonus ablation & missing weights notebook
├── bonus_ablation_results.json         # Exported 4-variant ablation + McNemar results (after Colab run)
├── option2_results.json                # Verified Option 2 5-fold CV and held-out test results
├── verified_metrics.json               # Verified Assignment 1 and Assignment 2 metrics
├── requirements.txt / packages.txt     # CPU PyTorch, Ultralytics, Streamlit Cloud dependencies
├── data_splits/                        # Shared CSV split and PlantSeg metadata tables
├── sample_images/                      # Held-out test leaf samples for quick testing
├── weights/                            # Lightweight real checkpoints (<100 MB, <1 GB RAM)
└── pipeline/
    ├── proposed_model.py               # Bonus Option 1: LeafGate-EfficientNet + ablation variants
    ├── classify.py                     # LeafGate-EfficientNet, A1 classical/CNNs, 4 A2 CNNs
    ├── fusion.py                       # Option 2a score ensemble & Option 2b feature fusion
    ├── gradcam.py                      # Side-by-side Vanilla vs. LeafGate Grad-CAM
    ├── detect.py                       # Live YOLOv8n + lazy drop-in Faster R-CNN, RetinaNet, SSD300
    ├── segment.py                      # Lazy drop-in U-Net, DeepLabV3+, FCN, FPN
    ├── utils.py                        # Image validation, transforms, HOG/LBP/Gabor
    └── unified.py                      # Single analyze(image) entry point
```

## Local Setup & Drop-In Heavy Weights

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(Optional for local heavy PlantSeg segmentation drop-in: `pip install segmentation-models-pytorch`)*
2. Drop any heavy `.pth` PlantSeg checkpoints from Google Drive (`seg_unet_resnet34.pth` / `unet_best.pt`, `JanaAlsaaq_A2_RetinaNet.pth`, `RenadAlmadani_A2_FasterRCNN.pth`, etc.) into `weights/` — the pipeline auto-detects and lazy-loads them on demand.
3. Launch Streamlit:
   ```bash
   streamlit run app.py
   ```

## Disclaimer

This software was developed strictly for educational coursework in CPCS-432 at King Abdulaziz University and must not be used for agricultural crop diagnosis, pesticide decisions, or medical advice.
