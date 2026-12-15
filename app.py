"""PlantCare AI Streamlit Web Application."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image
import streamlit as st

from pipeline.unified import PlantCarePipeline
from pipeline.utils import load_json, open_image_bounded, validate_uploaded_image

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="PlantCare AI — Tomato Leaf Analysis",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom light green theme styling
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F8FAF7;
    }
    .plantcare-header {
        background: linear-gradient(120deg, #1B4332 0%, #2D6A4F 100%);
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1rem;
    }
    .plantcare-header h1 {
        color: #FFFFFF;
        margin: 0;
        font-size: 1.75rem;
    }
    .plantcare-header p {
        color: #D8F3DC;
        margin: 0.25rem 0 0 0;
        font-size: 0.95rem;
    }
    .verdict-card {
        background-color: #FFFFFF;
        border: 1px solid #B7E4C7;
        border-left: 6px solid #2D6A4F;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .disclaimer-box {
        background-color: #FEF3C7;
        border-left: 5px solid #D97706;
        padding: 0.9rem 1.1rem;
        border-radius: 8px;
        color: #78350F;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading PlantCare AI models once at startup...")
def get_pipeline() -> PlantCarePipeline:
    return PlantCarePipeline(BASE_DIR / "config.yaml")


@st.cache_data
def get_reference_data() -> tuple[dict, dict, list]:
    vm = load_json(BASE_DIR / "verified_metrics.json")
    opt2 = load_json(BASE_DIR / "option2_results.json")
    manifest = load_json(BASE_DIR / "sample_images" / "manifest.json")
    if not isinstance(manifest, list):
        manifest = []
    return vm, opt2, manifest


def main() -> None:
    st.markdown(
        """
        <div class="plantcare-header">
            <h1>PlantCare AI — Tomato Leaf Disease Analysis</h1>
            <p>Unified Classification, Option 2 Multi-Model Fusion, Grad-CAM, Detection &amp; Segmentation · CPCS-432 Group 10 · King Abdulaziz University</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pipeline = get_pipeline()
    vm, opt2, sample_manifest = get_reference_data()
    cfg = pipeline.config
    weight_status = pipeline.get_weight_status()

    # Sidebar controls
    with st.sidebar:
        st.header("Analysis Settings")
        run_cls = st.checkbox("Classification (A1 + A2)", value=True)
        run_opt2 = st.checkbox("Option 2 Multi-Model Fusion", value=True)
        run_gcam = st.checkbox("Grad-CAM Explainability", value=True)
        run_det = st.checkbox("Object Detection (PlantSeg)", value=True)
        run_seg = st.checkbox("Lesion Segmentation (PlantSeg)", value=True)

        st.divider()
        a2_opts = list(cfg["classification"]["a2_models"].keys())
        a1_cnn_opts = list(cfg["classification"]["a1_cnn_models"].keys())
        a1_cls_opts = list(cfg["classification"]["a1_classical_models"].keys())

        selected_cls = st.multiselect(
            "Classifiers to display",
            options=a2_opts + a1_cnn_opts + a1_cls_opts,
            default=a2_opts + ["cnn_with_dropout", "hog_ann", "lbp_svm"],
            format_func=lambda k: (
                cfg["classification"]["a2_models"].get(k)
                or cfg["classification"]["a1_cnn_models"].get(k)
                or cfg["classification"]["a1_classical_models"].get(k)
            )["display_name"],
        )

        gradcam_model = st.selectbox(
            "Grad-CAM Backbone",
            options=a2_opts,
            index=0,
            format_func=lambda k: cfg["classification"]["a2_models"][k]["display_name"],
        )

        det_model = st.selectbox(
            "Object Detector",
            options=list(cfg["detection"]["models"].keys()),
            index=0,
            format_func=lambda k: cfg["detection"]["models"][k]["display_name"],
        )
        conf_th = st.slider("Detection Confidence Threshold", 0.10, 0.80, 0.25, 0.05)

        seg_model = st.selectbox(
            "Segmentation Model",
            options=list(cfg["segmentation"]["models"].keys()),
            index=0,
            format_func=lambda k: cfg["segmentation"]["models"][k]["display_name"],
        )
        allow_preview = st.checkbox(
            "Show HSV preview if Colab PlantSeg weights are absent",
            value=True,
            help="When trained PlantSeg .pth/.pt weights are not in weights/, shows an explicitly labeled color-threshold preview.",
        )

    tab_analyze, tab_compare, tab_about = st.tabs([
        "Analyze Image",
        "Model Comparison & Option 2",
        "About & Disclaimer",
    ])

    with tab_analyze:
        col_in1, col_in2 = st.columns([1.15, 1])
        input_img: Image.Image | None = None
        input_caption = ""

        with col_in1:
            uploaded = st.file_uploader(
                "Upload a tomato leaf photo (JPG, PNG, WEBP, max 10 MB)",
                type=["jpg", "jpeg", "png", "webp"],
            )
            if uploaded is not None:
                pil_img, err = validate_uploaded_image(
                    uploaded.getvalue(),
                    filename=uploaded.name,
                    max_mb=cfg["validation"]["max_upload_mb"],
                    allowed_extensions=tuple(cfg["validation"]["allowed_extensions"]),
                )
                if err:
                    st.error(err)
                else:
                    input_img = pil_img
                    input_caption = f"Uploaded: {uploaded.name} ({pil_img.width}x{pil_img.height})"

        with col_in2:
            sample_labels = [
                f"{m['sample_file']} — Ground Truth: {m['label']} ({m['original_filename']})"
                for m in sample_manifest
            ]
            if sample_labels:
                chosen_idx = st.selectbox(
                    "Or pick a sample leaf from the held-out test set:",
                    options=range(len(sample_labels)),
                    format_func=lambda i: sample_labels[i],
                )
                if input_img is None:
                    chosen = sample_manifest[chosen_idx]
                    spath = BASE_DIR / "sample_images" / chosen["sample_file"]
                    if spath.exists():
                        input_img = open_image_bounded(spath, 1024)
                        input_caption = f"Test Sample: {chosen['original_filename']} (True Label: {chosen['label']})"
            else:
                st.info("No pre-loaded sample images found in sample_images/. Upload an image on the left.")

        if input_img is not None:
            tasks = []
            if run_cls:
                tasks.append("classification")
            if run_opt2:
                tasks.append("fusion")
            if run_gcam:
                tasks.append("gradcam")
            if run_det:
                tasks.append("detection")
            if run_seg:
                tasks.append("segmentation")

            if not tasks:
                st.warning("Select at least one task in the sidebar.")
            else:
                with st.spinner("Running PlantCare AI models..."):
                    res = pipeline.analyze(
                        input_img,
                        tasks=tasks,
                        cls_models=selected_cls if selected_cls else None,
                        det_models=[det_model] if run_det else None,
                        seg_models=[seg_model] if run_seg else None,
                        gradcam_model=gradcam_model,
                        conf_threshold=conf_th,
                        allow_preview_fallback=allow_preview,
                    )

                # Option 2 Multi-Model Verdict Banner
                if run_opt2 and res.get("option2"):
                    score_ens = res["option2"].get("score_ensemble", {})
                    feat_fus = res["option2"].get("feature_fusion", {})
                    agreement_txt = score_ens.get("agreement", "N/A").replace(" models agree", " Agree")
                    with st.container(border=True):
                        v1, v2, v3, v4 = st.columns(4)
                        v1.metric(
                            "Option 2a: Weighted Ensemble",
                            score_ens.get("label", "N/A"),
                            f"{score_ens.get('confidence', 0.0):.1%} confidence",
                        )
                        v2.metric(
                            "Option 2b: Feature Fusion",
                            feat_fus.get("label", "N/A"),
                            f"{feat_fus.get('confidence', 0.0):.1%} confidence",
                        )
                        v3.metric(
                            "Cross-Model Agreement",
                            agreement_txt,
                            f"Unweighted: {score_ens.get('unweighted_label', 'N/A')}",
                        )
                        v4.metric(
                            "Total Pipeline Latency",
                            f"{res['timing_ms'].get('total_ms', 0.0):.0f} ms",
                            f"Cls: {res['timing_ms'].get('classification_ms', 0.0):.0f} ms",
                        )

                # 4-Column Visual Output Row
                vis_cols = st.columns(4)
                with vis_cols[0]:
                    st.subheader("Input Leaf")
                    st.image(input_img, caption=input_caption, width="stretch")

                with vis_cols[1]:
                    st.subheader("Grad-CAM Heatmap")
                    gcam = res.get("gradcam")
                    if gcam and gcam.get("status") == "ok":
                        st.image(
                            gcam["overlay_image"],
                            caption=f"{cfg['classification']['a2_models'][gradcam_model]['display_name']} -> {gcam['target_class']} ({gcam['confidence']:.1%})",
                            width="stretch",
                        )
                    else:
                        st.info("Enable Grad-CAM in the sidebar to view spatial attribution.")

                with vis_cols[2]:
                    st.subheader("Lesion Detection")
                    det_out = res.get("detection", {}).get(det_model)
                    if det_out:
                        st.image(
                            det_out["overlay_image"],
                            caption=f"{det_out['name']}: {det_out['num_boxes']} box(es) · {det_out['inference_ms']:.0f} ms",
                            width="stretch",
                        )
                        if det_out["is_fallback_preview"]:
                            st.caption("Showing HSV color preview; drop Colab PlantSeg weights into `weights/` for trained detector boxes.")
                    else:
                        st.info("Detection task disabled.")

                with vis_cols[3]:
                    st.subheader("Lesion Segmentation")
                    seg_out = res.get("segmentation", {}).get(seg_model)
                    if seg_out:
                        st.image(
                            seg_out["overlay_image"],
                            caption=f"{seg_out['name']}: {seg_out['lesion_area_pct']:.1f}% area · {seg_out['inference_ms']:.0f} ms",
                            width="stretch",
                        )
                        if seg_out["is_fallback_preview"]:
                            st.caption("Showing HSV mask preview; drop Colab PlantSeg weights into `weights/` for trained U-Net/DeepLabV3+ masks.")
                    else:
                        st.info("Segmentation task disabled.")

                # Side-by-side member model predictions table & chart
                if run_cls and res.get("classification"):
                    st.subheader("All Members' Model Predictions")
                    rows = []
                    for item in res["classification"]:
                        rows.append({
                            "Stage": item["stage"],
                            "Model": item["name"],
                            "Member": item["member"],
                            "Predicted Label": item["label"],
                            "Confidence": round(item["confidence"], 4),
                            "P(Diseased)": round(item["prob_diseased"], 4),
                            "Time (ms)": round(item["inference_ms"], 1),
                        })
                    if run_opt2 and res.get("option2"):
                        se = res["option2"].get("score_ensemble", {})
                        ff = res["option2"].get("feature_fusion", {})
                        if se.get("status") == "ok":
                            rows.append({
                                "Stage": "Option 2 (Main Contribution)",
                                "Model": "Score-Level Weighted Ensemble",
                                "Member": "All 4 Members",
                                "Predicted Label": se["label"],
                                "Confidence": round(se["confidence"], 4),
                                "P(Diseased)": round(se["prob_diseased"], 4),
                                "Time (ms)": round(se["inference_ms"], 1),
                            })
                        if ff.get("status") == "ok":
                            rows.append({
                                "Stage": "Option 2 (Main Contribution)",
                                "Model": "HOG+LBP+Deep Feature Fusion",
                                "Member": "All 4 Members",
                                "Predicted Label": ff["label"],
                                "Confidence": round(ff["confidence"], 4),
                                "P(Diseased)": round(ff["prob_diseased"], 4),
                                "Time (ms)": round(ff["inference_ms"], 1),
                            })

                    df_pred = pd.DataFrame(rows)
                    c_tbl, c_bar = st.columns([1.3, 1])
                    with c_tbl:
                        st.dataframe(df_pred, width="stretch", hide_index=True)
                    with c_bar:
                        chart_df = df_pred.set_index("Model")[["P(Diseased)"]]
                        st.bar_chart(chart_df, height=320)

    with tab_compare:
        st.header("Option 2 Evaluation & Group Model Comparison")
        if opt2:
            st.subheader("Option 2 Ablation Results (5-Fold CV & Held-Out Test Set)")
            st.caption(opt2.get("metadata", {}).get("note", ""))

            ab_rows = []
            ab_chart_rows = []
            for k, v in opt2.get("single_models", {}).items():
                label = f"Single: {v['name']} ({v['input_size']}px)"
                ab_rows.append({
                    "Method": label,
                    "5-Fold CV Acc": f"{v['cv_acc_mean']:.4f} ± {v['cv_acc_std']:.4f}",
                    "5-Fold CV F1": f"{v['cv_f1_mean']:.4f} ± {v['cv_f1_std']:.4f}",
                    "Test Acc": round(v["test"]["accuracy"], 4),
                    "Test F1": round(v["test"]["f1_macro"], 4),
                    "CPU ms/img": f"{v['cpu_inference_ms']:.1f}",
                })
                ab_chart_rows.append({
                    "Method": label,
                    "5-Fold CV Acc": round(float(v["cv_acc_mean"]), 4),
                    "Test Acc": round(float(v["test"]["accuracy"]), 4),
                })
            for k in ["unweighted_average", "top3_weighted_no_mobilenet", "weighted_ensemble"]:
                v = opt2.get("option2_ensembles", {}).get(k)
                if v:
                    ab_rows.append({
                        "Method": v["name"],
                        "5-Fold CV Acc": f"{v['cv_acc_mean']:.4f} ± {v['cv_acc_std']:.4f}",
                        "5-Fold CV F1": f"{v['cv_f1_mean']:.4f} ± {v['cv_f1_std']:.4f}",
                        "Test Acc": round(v["test"]["accuracy"], 4),
                        "Test F1": round(v["test"]["f1_macro"], 4),
                        "CPU ms/img": f"{v['cpu_inference_ms']:.1f}",
                    })
                    ab_chart_rows.append({
                        "Method": v["name"],
                        "5-Fold CV Acc": round(float(v["cv_acc_mean"]), 4),
                        "Test Acc": round(float(v["test"]["accuracy"]), 4),
                    })
            for k in ["handcrafted_only", "deep_only", "fused"]:
                v = opt2.get("option2_feature_fusion", {}).get(k)
                if v:
                    ab_rows.append({
                        "Method": v["name"],
                        "5-Fold CV Acc": f"{v['cv_acc_mean']:.4f} ± {v['cv_acc_std']:.4f}",
                        "5-Fold CV F1": f"{v['cv_f1_mean']:.4f} ± {v['cv_f1_std']:.4f}",
                        "Test Acc": round(v["test"]["accuracy"], 4),
                        "Test F1": round(v["test"]["f1_macro"], 4),
                        "CPU ms/img": f"{opt2['option2_feature_fusion'].get('total_feature_fusion_ms', 0.0):.1f}" if k == "fused" else "—",
                    })
                    ab_chart_rows.append({
                        "Method": v["name"],
                        "5-Fold CV Acc": round(float(v["cv_acc_mean"]), 4),
                        "Test Acc": round(float(v["test"]["accuracy"]), 4),
                    })
            hyb = opt2.get("option2_hybrid")
            if hyb:
                ab_rows.append({
                    "Method": hyb["name"],
                    "5-Fold CV Acc": f"{hyb['cv_acc_mean']:.4f} ± {hyb['cv_acc_std']:.4f}",
                    "5-Fold CV F1": f"{hyb['cv_f1_mean']:.4f} ± {hyb['cv_f1_std']:.4f}",
                    "Test Acc": round(hyb["test"]["accuracy"], 4),
                    "Test F1": round(hyb["test"]["f1_macro"], 4),
                    "CPU ms/img": f"{hyb['cpu_inference_ms']:.1f}",
                })
                ab_chart_rows.append({
                    "Method": hyb["name"],
                    "5-Fold CV Acc": round(float(hyb["cv_acc_mean"]), 4),
                    "Test Acc": round(float(hyb["test"]["accuracy"]), 4),
                })
            st.dataframe(pd.DataFrame(ab_rows), width="stretch", hide_index=True)

            if ab_chart_rows:
                st.caption("Option 2 5-Fold CV vs. Held-Out Test Accuracy")
                st.bar_chart(pd.DataFrame(ab_chart_rows).set_index("Method"), height=340)

        st.divider()
        st.subheader("Verified Assignment 2 Benchmarks (Fine-Tuned on Colab GPU)")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Classification (Mendeley Tomato, 160 Test)**")
            a2_cls_df = pd.DataFrame(vm.get("a2_classification", []))
            st.dataframe(a2_cls_df[["member", "model", "input_size", "cv_acc_mean", "test_acc", "test_f1", "trainable_params"]], width="stretch", hide_index=True)
            if not a2_cls_df.empty:
                a2_chart_df = a2_cls_df[["model", "cv_acc_mean", "test_acc"]].rename(
                    columns={"cv_acc_mean": "5-Fold CV Acc", "test_acc": "Test Acc"}
                ).set_index("model")
                st.bar_chart(a2_chart_df, height=280)
        with c2:
            st.markdown("**Object Detection (PlantSeg, 133 Test)**")
            st.dataframe(pd.DataFrame(vm.get("a2_detection", []))[["member", "model", "map_50", "map_50_95", "precision", "recall", "trainable_params"]], width="stretch", hide_index=True)
            st.markdown("**Binary Lesion Segmentation (PlantSeg, 133 Test)**")
            st.dataframe(pd.DataFrame(vm.get("a2_segmentation", []))[["member", "model", "input_size", "iou_per_image", "dice_per_image", "pixel_acc"]], width="stretch", hide_index=True)

    with tab_about:
        st.header("About PlantCare AI")
        st.markdown(
            """
            <div class="disclaimer-box">
            <strong>Educational Use Only Disclaimer:</strong> PlantCare AI was developed for academic coursework
            (CPCS-432 Artificial Intelligence II, King Abdulaziz University). Model predictions, heatmaps,
            bounding boxes, and lesion masks are intended solely for educational demonstration and research
            purposes, not for commercial agricultural diagnosis, pesticide decisions, or medical use.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.subheader("Group Members & Integrated Models")
        team_df = pd.DataFrame([
            {"Member": "Jana Faisal Alsaaq", "ID": "2307616", "Section": "EAR (Team Leader)", "A1 Features": "HOG & ORB (Potato)", "A2 Classifier": "ResNet50 (224px)", "A2 Detector": "RetinaNet ResNet50-FPN v2 (512-640)", "A2 Segmenter": "FCN ResNet50 (256)"},
            {"Member": "Aisha Abdulrahman Mughrbil", "ID": "2307330", "Section": "EAR", "A1 Features": "LBP & SIFT (Potato)", "A2 Classifier": "DenseNet121 (224px)", "A2 Detector": "SSD300 VGG16 (300)", "A2 Segmenter": "FPN ResNet34 (256)"},
            {"Member": "Renad Hassan Almadani", "ID": "2206593", "Section": "EAR", "A1 Features": "HOG & ORB (Tomato)", "A2 Classifier": "EfficientNetB0 (224px)", "A2 Detector": "Faster R-CNN ResNet50-FPN (640)", "A2 Segmenter": "DeepLabV3+ ResNet50 (512)"},
            {"Member": "Layal Reda Mazi", "ID": "2305855", "Section": "FAR", "A1 Features": "LBP & Gabor (Tomato)", "A2 Classifier": "MobileNetV2 (128px)", "A2 Detector": "YOLOv8n (640)", "A2 Segmenter": "U-Net ResNet34 (512)"},
        ])
        st.dataframe(team_df, width="stretch", hide_index=True)

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.subheader("Datasets Used")
            st.markdown(
                "- **Classification**: *Tomato Leaf Image Dataset for Disease Analysis in Real-World Environment* (Mendeley Data, 2024) — 1,030 images (696 train / 174 val / 160 held-out test, 5 stratified folds).\n"
                "- **Detection & Segmentation**: *PlantSeg Tomato Subset* (Zenodo, CC-BY-NC) — 667 images (460 train / 74 val / 133 test), 7 tomato diseases, 6,348 COCO bounding boxes, binary pixel lesion masks."
            )
            st.subheader("Modular Pipeline Overview (`pipeline/`)")
            st.markdown(
                "- `classify.py`: Runs A1 classical models, A1 scratch CNNs, and all 4 A2 pretrained CNNs.\n"
                "- `fusion.py`: Computes Option 2a weighted score ensemble and Option 2b HOG+LBP+deep feature fusion.\n"
                "- `gradcam.py`: Generates spatial Grad-CAM heatmaps for any selected A2 backbone.\n"
                "- `detect.py` & `segment.py`: Run PlantSeg lesion detectors and binary segmentation models.\n"
                "- `unified.py`: Exposes the single `analyze(image)` entry point used by `app.py`."
            )
        with col_d2:
            st.subheader("Live Loaded Weights Status")
            st.json(weight_status)


if __name__ == "__main__":
    main()
