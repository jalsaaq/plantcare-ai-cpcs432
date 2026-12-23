"""PlantCare AI Streamlit web application for tomato leaf classification, detection, and segmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
import streamlit as st

from pipeline.proposed_model import LeafGateEfficientNet, count_model_parameters, estimate_model_flops
from pipeline.unified import PlantCarePipeline
from pipeline.utils import load_json, open_image_bounded, validate_uploaded_image

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="PlantCare AI — Tomato leaf disease analysis",
    page_icon=":material/eco:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading PlantCare AI models once at startup...")
def get_pipeline() -> PlantCarePipeline:
    return PlantCarePipeline(BASE_DIR / "config.yaml")


@st.cache_data
def get_reference_data() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    vm = load_json(BASE_DIR / "verified_metrics.json")
    opt2 = load_json(BASE_DIR / "option2_results.json")
    bonus = load_json(BASE_DIR / "bonus_ablation_results.json")
    manifest = load_json(BASE_DIR / "sample_images" / "manifest.json")
    if not isinstance(manifest, list):
        manifest = []
    return (
        vm if isinstance(vm, dict) else {},
        opt2 if isinstance(opt2, dict) else {},
        bonus if isinstance(bonus, dict) else {},
        manifest,
    )


@st.cache_data
def get_leafgate_architecture_specs() -> list[dict[str, Any]]:
    """Compute parameter counts and analytical MFLOPs for all 4 ablation variants."""
    rows: list[dict[str, Any]] = []
    for vkey, vcfg in LeafGateEfficientNet.VARIANT_CONFIGS.items():
        m = LeafGateEfficientNet.from_variant(vkey, pretrained=False)
        m.configure_trainable_layers(freeze_early_stem=True)
        pc = count_model_parameters(m)
        mflops = estimate_model_flops(m) / 1e6
        rows.append({
            "Variant": vcfg["display_name"],
            "Color-Prior Gate": "Yes" if vcfg["use_color_gate"] else "No",
            "CBAM": "Yes" if vcfg["use_cbam"] else "No",
            "Multi-Scale Head": "Yes" if vcfg["use_multiscale_head"] else "No",
            "Total Params": f"{pc['total_params']:,}",
            "MFLOPs": round(mflops, 1),
        })
    return rows


def _format_loc_label(spec: dict[str, Any], status: str) -> str:
    tag = "Trained Weights Live" if status in ("loaded_trained", "ready_drop_in") else "Drive Drop-In / HSV Preview"
    return f"{spec['display_name']} ({spec['member']}) — [{tag}]"


def _build_checkpoint_inventory(pipeline: PlantCarePipeline) -> pd.DataFrame:
    cfg = pipeline.config
    rows: list[dict[str, str]] = []

    bonus_cfg = cfg.get("proposed_bonus", {})
    lg_st = pipeline.classifier.leafgate_status
    rows.append({
        "Scope": "Option 1 (Proposed Architecture)",
        "Model": bonus_cfg.get("display_name", "LeafGate-EfficientNet"),
        "Member": bonus_cfg.get("member", "Group 10"),
        "Checkpoint File": pipeline.classifier.leafgate_weight_file or bonus_cfg.get("weight_file", "leafgate_efficientnet_best.pth"),
        "Status": "Loaded (Trained GPU Checkpoint)" if lg_st == "loaded_bonus_gpu" else "Not found in weights/",
    })

    for k, spec in cfg["classification"]["a2_models"].items():
        st_code = pipeline.classifier.a2_status.get(k, "missing_weights")
        st_label = {
            "loaded_finetuned_gpu": "Loaded (Full GPU Fine-Tuned)",
            "loaded_frozen_head_local": "Loaded (Lightweight Cloud Head)",
            "missing_weights": "Missing",
        }.get(st_code, st_code)
        rows.append({
            "Scope": "A2 Classification",
            "Model": spec["display_name"],
            "Member": spec["member"],
            "Checkpoint File": pipeline.classifier.a2_weight_files.get(k, spec["weight_file"]),
            "Status": st_label,
        })

    for k, spec in cfg["detection"]["models"].items():
        st_code = pipeline.detector.status.get(k, "drive_archive_only")
        wpath = pipeline.detector.weight_paths.get(k)
        st_label = {
            "loaded_trained": "Loaded (Trained Weights Live)",
            "ready_drop_in": "Detected On Disk (Lazy-Loaded On Demand)",
            "drive_archive_only": "Heavy .pth In Google Drive (Auto Drop-In Ready)",
            "missing_ultralytics_pkg": "Install ultralytics To Enable",
        }.get(st_code, st_code)
        rows.append({
            "Scope": "A2 Detection (PlantSeg)",
            "Model": spec["display_name"],
            "Member": spec["member"],
            "Checkpoint File": wpath.name if wpath else spec["weight_file"],
            "Status": st_label,
        })

    for k, spec in cfg["segmentation"]["models"].items():
        st_code = pipeline.segmenter.status.get(k, "drive_archive_only")
        wpath = pipeline.segmenter.weight_paths.get(k)
        st_label = {
            "loaded_trained": "Loaded (Trained Weights Live)",
            "ready_drop_in": "Detected On Disk (Lazy-Loaded On Demand)",
            "drive_archive_only": "Heavy .pth In Google Drive (Auto Drop-In Ready)",
            "missing_smp_pkg": "Install segmentation-models-pytorch To Enable",
        }.get(st_code, st_code)
        rows.append({
            "Scope": "A2 Segmentation (PlantSeg)",
            "Model": spec["display_name"],
            "Member": spec["member"],
            "Checkpoint File": wpath.name if wpath else spec["weight_file"],
            "Status": st_label,
        })

    opt2_st = pipeline.fusion.get_status()
    rows.append({
        "Scope": "Option 2 Fusion",
        "Model": "OOF Weighted Ensemble + HOG/LBP/Deep Fusion",
        "Member": "All 4 Members",
        "Checkpoint File": "option2_ensemble_config.json + option2_feature_fusion.joblib",
        "Status": f"Score: {opt2_st['score_ensemble']} | Fusion: {opt2_st['feature_fusion']}",
    })
    return pd.DataFrame(rows)


def main() -> None:
    with st.container(border=True):
        st.title("PlantCare AI — Tomato leaf disease analysis")
        st.caption(
            "Unified classification, Option 1 (LeafGate-EfficientNet), Option 2 multi-model fusion, "
            "side-by-side Grad-CAM, and PlantSeg detection & segmentation · CPCS-432 Group 10 · King Abdulaziz University"
        )

    pipeline = get_pipeline()
    vm, opt2, bonus, sample_manifest = get_reference_data()
    cfg = pipeline.config

    with st.sidebar:
        st.header("Analysis settings")
        run_bonus = st.checkbox("Option 1: LeafGate-EfficientNet", value=True, key="chk_bonus")
        run_cls = st.checkbox("Classification (A1 + A2 models)", value=True, key="chk_cls")
        run_opt2 = st.checkbox("Option 2 multi-model fusion", value=True, key="chk_opt2")
        run_gcam = st.checkbox("Side-by-side Grad-CAM explainability", value=True, key="chk_gcam")
        run_det = st.checkbox("Object detection (PlantSeg)", value=True, key="chk_det")
        run_seg = st.checkbox("Lesion segmentation (PlantSeg)", value=True, key="chk_seg")

        st.divider()
        a2_opts = list(cfg["classification"]["a2_models"].keys())
        a1_cnn_opts = list(cfg["classification"]["a1_cnn_models"].keys())
        a1_cls_opts = list(cfg["classification"]["a1_classical_models"].keys())

        selected_cls = st.multiselect(
            "Classifiers to display",
            options=a2_opts + a1_cnn_opts + a1_cls_opts,
            default=a2_opts + ["cnn_with_dropout", "hog_ann", "lbp_svm"],
            key="sel_cls_models",
            format_func=lambda k: (
                cfg["classification"]["a2_models"].get(k)
                or cfg["classification"]["a1_cnn_models"].get(k)
                or cfg["classification"]["a1_classical_models"].get(k)
            )["display_name"],
        )

        gradcam_model = st.selectbox(
            "Additional A2 Grad-CAM backbone",
            options=a2_opts,
            index=0,
            key="sel_gcam_model",
            format_func=lambda k: cfg["classification"]["a2_models"][k]["display_name"],
        )

        det_keys = list(cfg["detection"]["models"].keys())
        det_default_idx = next((i for i, k in enumerate(det_keys) if pipeline.detector.is_trained_available(k)), 0)
        det_model = st.selectbox(
            "Object detector",
            options=det_keys,
            index=det_default_idx,
            key="sel_det_model",
            format_func=lambda k: _format_loc_label(cfg["detection"]["models"][k], pipeline.detector.status.get(k, "drive_archive_only")),
        )
        conf_th = st.slider("Detection confidence threshold", 0.10, 0.80, 0.25, 0.05, key="sld_conf")

        seg_keys = list(cfg["segmentation"]["models"].keys())
        seg_default_idx = next((i for i, k in enumerate(seg_keys) if pipeline.segmenter.is_trained_available(k)), 0)
        seg_model = st.selectbox(
            "Segmentation model",
            options=seg_keys,
            index=seg_default_idx,
            key="sel_seg_model",
            format_func=lambda k: _format_loc_label(cfg["segmentation"]["models"][k], pipeline.segmenter.status.get(k, "drive_archive_only")),
        )
        is_cloud_lightweight = any(
            not pipeline.detector.is_trained_available(k) for k in det_keys
        ) or any(
            not pipeline.segmenter.is_trained_available(k) for k in seg_keys
        )
        if is_cloud_lightweight:
            st.caption(
                "Cloud mode (1 GB RAM cap): classifiers, LeafGate, Grad-CAM & YOLOv8n run live; "
                "heavy 93–166 MB PlantSeg .pth weights run live locally (demo video) with HSV preview here."
            )
        allow_preview = st.checkbox(
            "Show HSV preview when heavy Drive .pth weights are absent",
            value=True,
            key="chk_preview",
            help="Displays a clearly labeled color-threshold preview for heavy models archived in Google Drive.",
        )

    tab_analyze, tab_compare, tab_about = st.tabs(
        [
            ":material/biotech: Analyze image",
            ":material/analytics: Architectural ablation & model comparison",
            ":material/info: About, checkpoints & disclaimer",
        ],
        on_change="rerun",
    )

    if tab_analyze.open:
        with tab_analyze:
            col_in1, col_in2 = st.columns([1.15, 1])
            input_img: Image.Image | None = None
            input_caption = ""

            with col_in1:
                uploaded = st.file_uploader(
                    "Upload a tomato leaf photo (JPG, PNG, WEBP, max 10 MB)",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="file_upload",
                )
                if uploaded is not None:
                    pil_img, err = validate_uploaded_image(
                        uploaded.getvalue(),
                        filename=uploaded.name,
                        max_mb=cfg["validation"]["max_upload_mb"],
                        allowed_extensions=tuple(cfg["validation"]["allowed_extensions"]),
                    )
                    if err:
                        st.error(err, title="Invalid image upload")
                    else:
                        input_img = pil_img
                        input_caption = f"Uploaded: {uploaded.name} ({pil_img.width}×{pil_img.height})"

            with col_in2:
                sample_labels = [
                    f"{m['sample_file']} — Ground truth: {m['label']} ({m['original_filename']})"
                    for m in sample_manifest
                ]
                if sample_labels:
                    chosen_idx = st.selectbox(
                        "Or choose a held-out test leaf sample",
                        options=range(len(sample_labels)),
                        key="sel_sample",
                        format_func=lambda i: sample_labels[i],
                    )
                    if input_img is None:
                        chosen = sample_manifest[chosen_idx]
                        spath = BASE_DIR / "sample_images" / chosen["sample_file"]
                        if spath.exists():
                            input_img = open_image_bounded(spath, 1024)
                            input_caption = f"Held-out test leaf: {chosen['original_filename']} (True label: {chosen['label']})"
                else:
                    st.info("No pre-loaded sample images found in sample_images/. Upload a leaf image on the left.")

            if input_img is not None:
                tasks: list[str] = []
                if run_bonus:
                    tasks.append("bonus_leafgate")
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
                    st.warning("Select at least one analysis task in the sidebar.")
                else:
                    with st.spinner("Running PlantCare AI pipeline..."):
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

                    lg_res = res.get("leafgate") or {}
                    score_ens = res.get("option2", {}).get("score_ensemble", {})
                    feat_fus = res.get("option2", {}).get("feature_fusion", {})
                    agreement_txt = score_ens.get("agreement", "N/A").replace(" models agree", " agree")

                    with st.container(border=True):
                        v1, v2, v3, v4 = st.columns(4)
                        if run_bonus and lg_res.get("status") == "ok":
                            v1.metric(
                                "Option 1: LeafGate-EfficientNet",
                                lg_res["label"],
                                f"{lg_res['confidence']:.1%} conf · {lg_res['inference_ms']:.0f} ms",
                                height="stretch",
                            )
                        else:
                            v1.metric(
                                "Option 1: LeafGate-EfficientNet",
                                "Checkpoint unavailable",
                                "Place leafgate_efficientnet_best.pth in weights/",
                                delta_color="off",
                                height="stretch",
                            )
                        v2.metric(
                            "Option 2a: Weighted ensemble",
                            score_ens.get("label", "Disabled"),
                            f"{score_ens.get('confidence', 0.0):.1%} confidence" if score_ens else "Task disabled",
                            height="stretch",
                        )
                        v3.metric(
                            "Option 2b: Feature fusion",
                            feat_fus.get("label", "Disabled"),
                            f"{feat_fus.get('confidence', 0.0):.1%} · {agreement_txt}" if feat_fus else "Task disabled",
                            height="stretch",
                        )
                        v4.metric(
                            "Total pipeline latency",
                            f"{res['timing_ms'].get('total_ms', 0.0):.0f} ms",
                            f"Cls {res['timing_ms'].get('classification_ms', 0.0):.0f} ms · Det {res['timing_ms'].get('detection_ms', 0.0):.0f} ms",
                            height="stretch",
                        )

                    st.subheader("Visual explainability: Vanilla EfficientNetB0 vs. LeafGate-EfficientNet")
                    gcam_cmp = res.get("gradcam_comparison")
                    exp_cols = st.columns(4)
                    with exp_cols[0]:
                        st.image(
                            input_img,
                            caption=input_caption,
                            alt=f"Input tomato leaf photograph ({input_caption})",
                            width="stretch",
                        )
                    with exp_cols[1]:
                        if gcam_cmp and gcam_cmp.get("vanilla"):
                            vg = gcam_cmp["vanilla"]
                            st.image(
                                vg["overlay_image"],
                                caption=f"Vanilla EfficientNetB0 Grad-CAM: {vg['target_class']} ({vg['confidence']:.1%}) · border energy {vg['border_attention_pct']:.1f}%",
                                alt=f"Vanilla EfficientNetB0 Grad-CAM overlay highlighting {vg['target_class']} areas",
                                width="stretch",
                            )
                        else:
                            st.info("Enable Grad-CAM in the sidebar to view Vanilla EfficientNetB0 attribution.")
                    with exp_cols[2]:
                        if lg_res.get("status") == "ok" and lg_res.get("gate_overlay_image") is not None:
                            a3 = lg_res["learned_alphas"].get("alpha_s3", 0.0)
                            st.image(
                                lg_res["gate_overlay_image"],
                                caption=f"LeafGate Color-Prior Spatial Gate (Stage 3, alpha={a3:.3f})",
                                alt="Learned color-prior spatial lesion gate highlighting brown necrotic and yellow chlorotic pixels",
                                width="stretch",
                            )
                        else:
                            st.info("Color-Prior Spatial Gate map displays when `leafgate_efficientnet_best.pth` is loaded.")
                    with exp_cols[3]:
                        if gcam_cmp and gcam_cmp.get("leafgate"):
                            lg_cam = gcam_cmp["leafgate"]
                            delta_b = gcam_cmp.get("border_delta_pct", 0.0)
                            st.image(
                                lg_cam["overlay_image"],
                                caption=f"LeafGate-EfficientNet Grad-CAM: {lg_cam['target_class']} ({lg_cam['confidence']:.1%}) · border {lg_cam['border_attention_pct']:.1f}% ({delta_b:+.1f}%)",
                                alt=f"LeafGate-EfficientNet Grad-CAM overlay focusing on {lg_cam['target_class']} regions",
                                width="stretch",
                            )
                        elif res.get("gradcam") and gradcam_model != "efficientnet_b0":
                            gc_alt = res["gradcam"]
                            st.image(
                                gc_alt["overlay_image"],
                                caption=f"{cfg['classification']['a2_models'][gradcam_model]['display_name']} Grad-CAM: {gc_alt['target_class']} ({gc_alt['confidence']:.1%})",
                                alt=f"Grad-CAM heatmap for {gradcam_model}",
                                width="stretch",
                            )
                        else:
                            st.info("LeafGate-EfficientNet Grad-CAM displays when `leafgate_efficientnet_best.pth` is loaded.")

                    st.subheader("PlantSeg lesion detection and segmentation")
                    if is_cloud_lightweight:
                        st.caption(
                            "Cloud mode (1 GB RAM cap): all classifiers, LeafGate-EfficientNet, Grad-CAM, and YOLOv8n run live here; "
                            "heavy 93–166 MB PlantSeg checkpoints run live locally (shown in the demo video) and use HSV preview on Cloud."
                        )
                    loc_cols = st.columns(2)
                    with loc_cols[0]:
                        det_out = res.get("detection", {}).get(det_model)
                        if det_out:
                            is_trained_det = det_out.get("weight_status") == "loaded_trained"
                            if is_trained_det:
                                badge = f"Trained weights ({det_out['weight_file']})"
                            elif det_out.get("is_fallback_preview"):
                                badge = "HSV color preview (heavy .pth absent)"
                            else:
                                badge = f"Weights absent ({det_out['weight_file']}) · preview disabled"
                            st.image(
                                det_out["overlay_image"],
                                caption=f"{det_out['name']}: {det_out['num_boxes']} box(es) · {det_out['inference_ms']:.0f} ms · {badge}",
                                alt=f"Object detection overlay from {det_out['name']} with {det_out['num_boxes']} bounding boxes",
                                width="stretch",
                            )
                            if not is_trained_det:
                                fb_msg = det_out.get("fallback_message") or (
                                    f"Optional heavy PlantSeg weights `weights/{det_out['weight_file']}` are not present locally."
                                )
                                if det_out.get("is_fallback_preview"):
                                    st.info(fb_msg, icon=":material/info:")
                                else:
                                    st.warning(fb_msg, icon=":material/warning:")
                            if det_out["boxes"]:
                                det_df = pd.DataFrame([
                                    {
                                        "Disease / Label": b["label"].replace("tomato_", ""),
                                        "Confidence": round(float(b["confidence"]), 3),
                                        "Box [x1, y1, x2, y2]": [round(v, 1) for v in b["box"]],
                                    }
                                    for b in det_out["boxes"]
                                ])
                                st.dataframe(
                                    det_df,
                                    hide_index=True,
                                    width="stretch",
                                    alt="Detected lesion bounding boxes and confidence scores",
                                )
                        else:
                            st.info("Detection task disabled in the sidebar.")

                    with loc_cols[1]:
                        seg_out = res.get("segmentation", {}).get(seg_model)
                        if seg_out:
                            is_trained_seg = seg_out.get("weight_status") == "loaded_trained"
                            if is_trained_seg:
                                badge = f"Trained weights ({seg_out['weight_file']})"
                            elif seg_out.get("is_fallback_preview"):
                                badge = "HSV mask preview (heavy .pth absent)"
                            else:
                                badge = f"Weights absent ({seg_out['weight_file']}) · preview disabled"
                            st.image(
                                seg_out["overlay_image"],
                                caption=f"{seg_out['name']}: {seg_out['lesion_area_pct']:.1f}% lesion area · {seg_out['inference_ms']:.0f} ms · {badge}",
                                alt=f"Binary lesion segmentation overlay from {seg_out['name']} marking {seg_out['lesion_area_pct']:.1f} percent of pixels",
                                width="stretch",
                            )
                            if not is_trained_seg:
                                fb_msg = seg_out.get("fallback_message") or (
                                    f"Optional heavy PlantSeg weights `weights/{seg_out['weight_file']}` are not present locally."
                                )
                                if seg_out.get("is_fallback_preview"):
                                    st.info(fb_msg, icon=":material/info:")
                                else:
                                    st.warning(fb_msg, icon=":material/warning:")
                        else:
                            st.info("Segmentation task disabled in the sidebar.")

                    if run_cls and res.get("classification"):
                        st.subheader("All members' model predictions")
                        rows: list[dict[str, Any]] = []
                        if run_bonus and lg_res.get("status") == "ok":
                            rows.append({
                                "Stage": "Option 1 (Proposed Architecture)",
                                "Model": lg_res["name"],
                                "Member": lg_res["member"],
                                "Predicted label": lg_res["label"],
                                "Confidence": round(lg_res["confidence"], 4),
                                "P(Diseased)": round(lg_res["prob_diseased"], 4),
                                "Time (ms)": round(lg_res["inference_ms"], 1),
                            })
                        for item in res["classification"]:
                            rows.append({
                                "Stage": item["stage"],
                                "Model": item["name"],
                                "Member": item["member"],
                                "Predicted label": item["label"],
                                "Confidence": round(item["confidence"], 4),
                                "P(Diseased)": round(item["prob_diseased"], 4),
                                "Time (ms)": round(item["inference_ms"], 1),
                            })
                        if run_opt2 and res.get("option2"):
                            if score_ens.get("status") == "ok":
                                rows.append({
                                    "Stage": "Option 2a (Ensemble)",
                                    "Model": "Score-Level Weighted Ensemble",
                                    "Member": "All 4 Members",
                                    "Predicted label": score_ens["label"],
                                    "Confidence": round(score_ens["confidence"], 4),
                                    "P(Diseased)": round(score_ens["prob_diseased"], 4),
                                    "Time (ms)": round(score_ens["inference_ms"], 1),
                                })
                            if feat_fus.get("status") == "ok":
                                rows.append({
                                    "Stage": "Option 2b (Fusion)",
                                    "Model": "HOG+LBP+Deep Feature Fusion",
                                    "Member": "All 4 Members",
                                    "Predicted label": feat_fus["label"],
                                    "Confidence": round(feat_fus["confidence"], 4),
                                    "P(Diseased)": round(feat_fus["prob_diseased"], 4),
                                    "Time (ms)": round(feat_fus["inference_ms"], 1),
                                })

                        df_pred = pd.DataFrame(rows)
                        c_tbl, c_bar = st.columns([1.35, 1])
                        with c_tbl:
                            st.dataframe(
                                df_pred,
                                width="stretch",
                                hide_index=True,
                                alt="Predicted disease label, confidence, and inference latency across all integrated models",
                            )
                        with c_bar:
                            chart_df = df_pred.set_index("Model")[["P(Diseased)"]]
                            st.bar_chart(
                                chart_df,
                                height=340,
                                alt="Predicted diseased probability across integrated classification models",
                            )

    if tab_compare.open:
        with tab_compare:
            st.header("Option 1 controlled architectural ablation (LeafGate-EfficientNet)")
            st.caption(
                "4-variant architectural study on the shared Mendeley Tomato split "
                "(870 development images across 5 stratified folds, seed=42; single untouched evaluation on 160 held-out test images)."
            )

            if bonus and bonus.get("variants"):
                v_van = bonus["variants"]["vanilla_efficientnet_b0"]
                v_cbam = bonus["variants"]["efficientnet_b0_cbam"]
                v_lg = bonus["variants"]["leafgate_efficientnet"]

                k1, k2, k3, k4 = st.columns(4)
                k1.metric(
                    "Best held-out test accuracy",
                    f"{v_cbam['test']['accuracy']*100:.2f}%",
                    f"EfficientNetB0 + CBAM (F1 {v_cbam['test']['macro_f1']:.4f}, 0 FN)",
                    height="stretch",
                )
                k2.metric(
                    "CBAM false-positive reduction",
                    "-33.3%",
                    f"{v_van['test']['fp']} → {v_cbam['test']['fp']} FP · {v_cbam['cpu_inference_ms']:.2f} ms CPU",
                    height="stretch",
                )
                k3.metric(
                    "Top 5-fold CV & test ROC-AUC",
                    f"{v_lg['test']['roc_auc']:.4f}",
                    f"LeafGate Full · CV {v_lg['cv_acc_mean']*100:.2f}% ± {v_lg['cv_acc_std']*100:.2f}%",
                    height="stretch",
                )
                k4.metric(
                    "Disease recall (all 4 variants)",
                    "100.0%",
                    "0 missed diseased leaves (0 / 80 FN)",
                    height="stretch",
                )

                b_rows: list[dict[str, Any]] = []
                b_chart: list[dict[str, Any]] = []
                for vk in LeafGateEfficientNet.VARIANT_CONFIGS:
                    vd = bonus["variants"].get(vk)
                    if not vd:
                        continue
                    tm = vd["test"]
                    b_rows.append({
                        "Variant": vd["display_name"],
                        "Params": f"{vd['total_params']:,}",
                        "MFLOPs": vd["mflops"],
                        "CPU ms/img": vd["cpu_inference_ms"],
                        "5-Fold CV Acc": f"{vd['cv_acc_mean']:.4f} ± {vd['cv_acc_std']:.4f}",
                        "5-Fold CV F1": f"{vd['cv_f1_mean']:.4f} ± {vd['cv_f1_std']:.4f}",
                        "5-Fold CV AUC": f"{vd['cv_auc_mean']:.4f} ± {vd['cv_auc_std']:.4f}",
                        "Test Acc": round(tm["accuracy"], 4),
                        "Test F1": round(tm["macro_f1"], 4),
                        "Test AUC": round(tm["roc_auc"], 4),
                        "Recall (D)": round(tm["diseased_recall"], 4),
                        "FN / FP": f"{int(tm['fn'])} / {int(tm['fp'])}",
                    })
                    b_chart.append({
                        "Variant": vd["display_name"],
                        "5-Fold CV Acc": round(float(vd["cv_acc_mean"]), 4),
                        "Held-Out Test Acc": round(float(tm["accuracy"]), 4),
                        "Test ROC-AUC": round(float(tm["roc_auc"]), 4),
                    })
                st.dataframe(
                    pd.DataFrame(b_rows),
                    width="stretch",
                    hide_index=True,
                    alt="Controlled 4-variant ablation metrics for LeafGate-EfficientNet across 5-fold CV and held-out test set",
                )

                st.info(
                    "**When architectural modification helps vs. when fixed priors hurt:** Inserting adaptive **CBAM** attention "
                    "at stages 3 and 5 (`EfficientNetB0 + CBAM`, +4.3K params, +0.11%) achieves the strongest held-out test accuracy "
                    "(**96.25%**, Macro F1 **0.9624**, **0 FN**, cutting false positives by **33.3%** from 9 to 6 at faster **23.05 ms** CPU latency). "
                    "Adding the explicit agronomic **Color-Prior Gate** (`LeafGate-EfficientNet` full) preserves top 5-fold CV (**99.31% ± 0.48%**), "
                    "achieves the highest threshold-free ranking separability (**0.9997** CV / **0.9956** test ROC-AUC), and maintains **100% disease recall (0 FN)**, "
                    "but shifts probability calibration conservatively upward on sun-glared or naturally yellowing healthy test leaves (16 FP at threshold 0.50; McNemar exact p = 0.0391 vs. Vanilla).",
                    title="Key ablation insight",
                    icon=":material/insights:",
                )

                st.bar_chart(
                    pd.DataFrame(b_chart).set_index("Variant"),
                    height=300,
                    alt="5-fold CV accuracy, held-out test accuracy, and test ROC-AUC across the four architectural variants",
                )
            else:
                spec_df = pd.DataFrame(get_leafgate_architecture_specs())
                st.dataframe(
                    spec_df,
                    width="stretch",
                    hide_index=True,
                    alt="Parameter counts and analytical MFLOPs for all four LeafGate-EfficientNet ablation variants",
                )

            arch_fig = BASE_DIR / "assets" / "paper_figs" / "fig_leafgate_architecture.png"
            cm_fig = BASE_DIR / "assets" / "paper_figs" / "fig_bonus_confusion_matrices.png"
            curve_fig = BASE_DIR / "assets" / "paper_figs" / "fig_bonus_training_curves.png"
            gcam_fig = BASE_DIR / "assets" / "paper_figs" / "fig_bonus_gradcam_comparison.png"

            if arch_fig.exists() or curve_fig.exists():
                fc1, fc2 = st.columns(2)
                if arch_fig.exists():
                    with fc1:
                        st.image(
                            str(arch_fig),
                            caption="LeafGate-EfficientNet internal architecture (Color-Prior Gate + CBAM + Multi-Scale Head)",
                            alt="Architectural block diagram of LeafGate-EfficientNet showing internal stages, color-prior branch, CBAM, and multi-scale head",
                            width="stretch",
                        )
                if curve_fig.exists():
                    with fc2:
                        st.image(
                            str(curve_fig),
                            caption="5-fold validation LS-Focal loss and Macro F1 curves (mean ± std)",
                            alt="Validation loss and macro F1 learning curves showing lower validation loss for LeafGate-EfficientNet across 16 epochs",
                            width="stretch",
                        )
            if cm_fig.exists():
                st.image(
                    str(cm_fig),
                    caption="Held-out test confusion matrices across all 4 ablation variants (0 FN across all variants; CBAM cuts FP from 9 to 6)",
                    alt="Four confusion matrices showing 71/9, 74/6, 65/15, and 64/16 healthy predictions and 80/80 diseased recall",
                    width="stretch",
                )
            if gcam_fig.exists():
                st.image(
                    str(gcam_fig),
                    caption="Side-by-side Grad-CAM and learned Color-Prior Spatial Gate comparison on held-out Mendeley test leaves",
                    alt="Four-row comparison of original leaves, Vanilla EfficientNetB0 Grad-CAM, LeafGate Color-Prior Gate, and LeafGate-EfficientNet Grad-CAM",
                    width="stretch",
                )

            st.divider()
            st.header("Option 2 multi-model framework & verified Assignment 2 benchmarks")
            if opt2:
                st.subheader("Option 2 ablation results (5-fold CV & held-out test set)")
                st.caption(opt2.get("metadata", {}).get("note", ""))

                ab_rows = []
                ab_chart_rows = []
                for _, v in opt2.get("single_models", {}).items():
                    label = f"Single: {v['name']} ({v['input_size']}px)"
                    ab_rows.append({
                        "Method": label,
                        "5-Fold CV Acc": f"{v['cv_acc_mean']:.4f} ± {v['cv_acc_std']:.4f}",
                        "5-Fold CV F1": f"{v['cv_f1_mean']:.4f} ± {v['cv_f1_std']:.4f}",
                        "Test Acc": round(v["test"]["accuracy"], 4),
                        "Test F1": round(v["test"]["f1_macro"], 4),
                        "CPU ms/img": f"{v['cpu_inference_ms']:.1f}",
                    })
                    ab_chart_rows.append({"Method": label, "5-Fold CV Acc": round(float(v["cv_acc_mean"]), 4), "Test Acc": round(float(v["test"]["accuracy"]), 4)})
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
                        ab_chart_rows.append({"Method": v["name"], "5-Fold CV Acc": round(float(v["cv_acc_mean"]), 4), "Test Acc": round(float(v["test"]["accuracy"]), 4)})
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
                        ab_chart_rows.append({"Method": v["name"], "5-Fold CV Acc": round(float(v["cv_acc_mean"]), 4), "Test Acc": round(float(v["test"]["accuracy"]), 4)})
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
                    ab_chart_rows.append({"Method": hyb["name"], "5-Fold CV Acc": round(float(hyb["cv_acc_mean"]), 4), "Test Acc": round(float(hyb["test"]["accuracy"]), 4)})
                st.dataframe(
                    pd.DataFrame(ab_rows),
                    width="stretch",
                    hide_index=True,
                    alt="Option 2 multi-model ablation table comparing single models, weighted ensemble, and feature fusion",
                )
                if ab_chart_rows:
                    st.bar_chart(
                        pd.DataFrame(ab_chart_rows).set_index("Method"),
                        height=320,
                        alt="Option 2 five-fold cross-validation versus held-out test accuracy",
                    )

            st.subheader("Verified Assignment 2 benchmarks (fine-tuned on GPU)")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Classification (Mendeley Tomato, 160 test)**")
                a2_cls_df = pd.DataFrame(vm.get("a2_classification", []))
                st.dataframe(
                    a2_cls_df[["member", "model", "input_size", "cv_acc_mean", "test_acc", "test_f1", "trainable_params"]],
                    width="stretch",
                    hide_index=True,
                    alt="Verified Assignment 2 GPU fine-tuned classification metrics across all four group members",
                )
            with c2:
                st.markdown("**Object detection (PlantSeg, 133 test)**")
                st.dataframe(
                    pd.DataFrame(vm.get("a2_detection", []))[["member", "model", "map_50", "map_50_95", "precision", "recall", "trainable_params"]],
                    width="stretch",
                    hide_index=True,
                    alt="Verified Assignment 2 PlantSeg object detection metrics across four detectors",
                )
                st.markdown("**Binary lesion segmentation (PlantSeg, 133 test)**")
                st.dataframe(
                    pd.DataFrame(vm.get("a2_segmentation", []))[["member", "model", "input_size", "iou_per_image", "dice_per_image", "pixel_acc"]],
                    width="stretch",
                    hide_index=True,
                    alt="Verified Assignment 2 PlantSeg binary lesion segmentation metrics across four segmenters",
                )

    if tab_about.open:
        with tab_about:
            st.header("About PlantCare AI")
            st.warning(
                "PlantCare AI was developed strictly for academic coursework (CPCS-432 Artificial Intelligence II, "
                "King Abdulaziz University). Model predictions, heatmaps, bounding boxes, and lesion masks are intended "
                "solely for educational demonstration and research purposes, not for commercial agricultural diagnosis, "
                "pesticide decisions, or medical use.",
                title="Educational use only disclaimer",
                icon=":material/warning:",
            )

            st.subheader("Group 10 members and integrated models")
            team_df = pd.DataFrame([
                {"Member": "Jana Faisal Alsaaq", "ID": "2307616", "Section": "EAR (Team Leader)", "A1 Features": "HOG & ORB (Potato)", "A2 Classifier": "ResNet50 (224px)", "A2 Detector": "RetinaNet ResNet50-FPN v2 (512-640)", "A2 Segmenter": "FCN ResNet50 (256)"},
                {"Member": "Aisha Abdulrahman Mughrbil", "ID": "2307330", "Section": "EAR", "A1 Features": "LBP & SIFT (Potato)", "A2 Classifier": "DenseNet121 (224px)", "A2 Detector": "SSD300 VGG16 (300)", "A2 Segmenter": "FPN ResNet34 (256)"},
                {"Member": "Renad Hassan Almadani", "ID": "2206593", "Section": "EAR", "A1 Features": "HOG & ORB (Tomato)", "A2 Classifier": "EfficientNetB0 (224px)", "A2 Detector": "Faster R-CNN ResNet50-FPN (640)", "A2 Segmenter": "DeepLabV3+ ResNet50 (512)"},
                {"Member": "Layal Reda Mazi", "ID": "2305855", "Section": "FAR", "A1 Features": "LBP & Gabor (Tomato)", "A2 Classifier": "MobileNetV2 (128px)", "A2 Detector": "YOLOv8n (640)", "A2 Segmenter": "U-Net ResNet34 (512)"},
            ])
            st.dataframe(
                team_df,
                width="stretch",
                hide_index=True,
                alt="Group 10 team members, student IDs, and assigned Assignment 1 and Assignment 2 models",
            )

            st.subheader("Active checkpoint status (Cloud lightweight vs. Google Drive drop-in)")
            st.caption(
                "Lightweight trained checkpoints (LeafGate-EfficientNet, Vanilla ablation baseline, A1/A2 classifiers, Option 2 fusion, "
                "and PlantSeg YOLOv8n `det_yolov8n.pt`) are bundled in the repository to stay under GitHub's 100 MB file limit and "
                "Streamlit Cloud's 1 GB RAM limit. Heavy PlantSeg checkpoints (93–166 MB `.pth` files) are archived in Google Drive and auto-loaded locally when placed in `weights/`."
            )
            inv_df = _build_checkpoint_inventory(pipeline)
            st.dataframe(
                inv_df,
                width="stretch",
                hide_index=True,
                alt="Live status of every model checkpoint indicating loaded weights versus Google Drive drop-in archive",
            )

            col_d1, col_d2 = st.columns(2)
            with col_d1:
                st.subheader("Datasets used")
                st.markdown(
                    "- **Classification:** *Tomato Leaf Image Dataset for Disease Analysis in Real-World Environment* (Mendeley Data, 2024) — 1,030 images (696 train / 174 val / 160 held-out test, 5 stratified folds, seed=42).\n"
                    "- **Detection & Segmentation:** *PlantSeg Tomato Subset* (Zenodo, CC-BY-NC) — 667 images (460 train / 74 val / 133 test), 7 tomato diseases, 6,348 COCO bounding boxes, binary pixel lesion masks."
                )
            with col_d2:
                st.subheader("Unified pipeline (`pipeline/`)")
                st.markdown(
                    "- `proposed_model.py` & `train_leafgate_bonus.py`: Option 1 **`LeafGate-EfficientNet`** (Color-Prior Gate + CBAM + Multi-Scale Head).\n"
                    "- `classify.py`: Runs `LeafGate-EfficientNet`, A1 classical & CNNs, and all 4 A2 pretrained CNNs.\n"
                    "- `fusion.py` & `train_option2_local.py`: Option 2a OOF weighted ensemble and Option 2b feature fusion.\n"
                    "- `gradcam.py`: Side-by-side Vanilla vs. `LeafGate-EfficientNet` Grad-CAM.\n"
                    "- `detect.py` & `segment.py`: Live `YOLOv8n` + lazy drop-in for all heavy PlantSeg `.pth` models.\n"
                    "- `unified.py`: Single `analyze(image)` entry point."
                )


if __name__ == "__main__":
    main()
