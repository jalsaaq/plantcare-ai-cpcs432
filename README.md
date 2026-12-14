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

## Project Overview

PlantCare AI combines all four members' Assignment 1 and Assignment 2 models into one modular Python package (`pipeline/`) and an interactive Streamlit web application (`app.py`):

- **Datasets & Shared Splits:**
  - *Classification:* Mendeley Tomato Leaf Disease Dataset (1,030 field photos: 696 train / 174 val / 160 held-out test, 5 stratified CV folds across the 870 development images).
  - *Detection & Segmentation:* PlantSeg Tomato Subset (667 images: 460 train / 74 val / 133 test, 7 disease classes, 6,348 bounding boxes, and binary lesion masks).
- **Option 2a — Score-Level Weighted Ensemble:** Combines the predicted probabilities of `EfficientNetB0`, `DenseNet121`, `ResNet50`, and `MobileNetV2` using simplex weights fitted strictly on 5-fold out-of-fold validation predictions (`97.13%` 5-fold CV accuracy, `90.00%` held-out test accuracy on CPU frozen backbones).
- **Option 2b — Handcrafted + Deep Feature Fusion:** Concatenates A1 `HOG + LBP` descriptors (`1,924` dims) with `L2`-normalized deep embeddings from all 4 A2 CNNs (`5,632` dims) via fold-safe `StandardScaler + PCA` branches and a logistic regression meta-classifier.
- **Explainability & Localization:** Computes Grad-CAM spatial attribution overlays for any selected A2 CNN backbone alongside PlantSeg bounding boxes and lesion masks behind a single `analyze(image)` entry point.

## Repository Structure

```text
PlantCare_Final_Project/
├── .streamlit/
│   └── config.toml                     # Streamlit theme and upload limit config
├── app.py                              # Streamlit web app (Analyze, Comparison, About)
├── config.yaml                         # Paths, validation limits, and model registry
├── train_option2_local.py              # Local 5-fold CV, ablation, and weight export
├── colab_train_export_all_weights.ipynb# Colab GPU training & weight export notebook
├── option2_results.json                # 5-fold CV and held-out test Option 2 results
├── verified_metrics.json               # Verified Assignment 1 and Assignment 2 metrics
├── requirements.txt                    # Python package requirements
├── packages.txt                        # System libraries (libgl1, libglib2.0-0) for cloud
├── data_splits/                        # Shared CSV split and PlantSeg metadata tables
├── sample_images/                      # Held-out test leaf samples for quick testing
├── weights/                            # Saved model checkpoints (.pth, .joblib, .json)
└── pipeline/
    ├── __init__.py
    ├── utils.py                        # Image validation, transforms, HOG/LBP/Gabor
    ├── classify.py                     # A1 classical, A1 scratch CNNs, A2 CNNs
    ├── fusion.py                       # Option 2a score ensemble and 2b feature fusion
    ├── gradcam.py                      # Grad-CAM heatmap generation
    ├── detect.py                       # Faster R-CNN, YOLOv8n, RetinaNet v2, SSD300
    ├── segment.py                      # U-Net, DeepLabV3+, FCN, FPN
    └── unified.py                      # Single analyze(image) pipeline entry point
```

## Local Setup & Running the App

1. Create or activate a Python 3.11–3.13 environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch Streamlit from the repository root:
   ```bash
   streamlit run app.py
   ```
3. Run the unified pipeline directly in Python:
   ```python
   from PIL import Image
   from pipeline import analyze

   img = Image.open("sample_images/sample_diseased_1.jpg")
   result = analyze(img)
   print(result["option2"]["score_ensemble"]["label"], result["timing_ms"])
   ```

## Training Full GPU Weights on Google Colab (Optional)

The repository includes trained CPU classification heads, A1 baselines, and Option 2 fusion weights in `weights/`. To export full GPU fine-tuned weights and PlantSeg detection/segmentation weights:

1. Open `colab_train_export_all_weights.ipynb` in Google Colab with a GPU runtime.
2. Run all cells to train and package `plantcare_weights_bundle.zip`.
3. Extract the exported `weights/` files and `option2_results.json` into the project root and restart Streamlit.

## Disclaimer

This software was developed strictly for educational coursework in CPCS-432 at King Abdulaziz University and must not be used for agricultural crop diagnosis, pesticide decisions, or medical advice.
