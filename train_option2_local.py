"""Local CPU training, 5-fold CV, and ablation study for PlantCare AI Option 2.

Uses the exact shared split and 5 stratified folds in data_splits/tomato_A1_split_and_folds.csv
with zero test-set leakage. Trains A1 baselines, 4 A2 pretrained heads, Option 2a Score-Level
Weighted Ensemble, and Option 2b Handcrafted + Deep Feature-Level Fusion.
"""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from pipeline.classify import (
    ScratchCNN,
    build_a2_classifier,
    extract_pooled_features,
    get_head_module,
)
from pipeline.fusion import optimize_ensemble_weights_oof
from pipeline.utils import (
    extract_gabor,
    extract_hog,
    extract_lbp,
    get_cls_transform,
    load_config,
)

SEED = 42


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist()
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, preds, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "f1_diseased": float(f1_score(y_true, preds, pos_label=1, zero_division=0)),
        "confusion_matrix": cm,
    }


def cv_summary(fold_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    accs = [m["accuracy"] for m in fold_metrics]
    f1s = [m["f1_macro"] for m in fold_metrics]
    return {
        "cv_acc_mean": float(np.mean(accs)),
        "cv_acc_std": float(np.std(accs, ddof=1)),
        "cv_f1_mean": float(np.mean(f1s)),
        "cv_f1_std": float(np.std(f1s, ddof=1)),
        "per_fold_acc": [round(a, 4) for a in accs],
    }


def locate_dataset_images(base_dir: Path, splits_csv: Path) -> list[dict[str, Any]]:
    cache_dir = base_dir.parent / "data_cache"
    img_index: dict[tuple[str, str], Path] = {}
    for p in cache_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            img_index[(p.parent.name.lower(), p.name)] = p

    records = []
    with open(splits_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            folder_key = "val" if row["split"] == "test" else "train"
            path = img_index.get((folder_key, row["file"]))
            if path is None:
                raise FileNotFoundError(f"Could not find {folder_key}/{row['file']} under {cache_dir}")
            records.append({
                "file": row["file"],
                "label": int(row["label"]),
                "split": row["split"],
                "fold": int(row["fold"]),
                "path": path,
            })
    return records


def train_linear_head_pytorch(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    dropout_p: float,
    epochs: int = 80,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
) -> tuple[nn.Sequential, float]:
    """Train regularized Dropout+Linear head on precomputed frozen embeddings."""
    seed_everything(SEED)
    in_dim = x_tr.shape[1]
    head = nn.Sequential(nn.Dropout(dropout_p), nn.Linear(in_dim, 2))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    ds = TensorDataset(torch.from_numpy(x_tr).float(), torch.from_numpy(y_tr).long())
    dl = DataLoader(ds, batch_size=64, shuffle=True)

    t0 = time.perf_counter()
    head.train()
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(head(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
    train_s = time.perf_counter() - t0
    head.eval()
    return head, train_s


@torch.no_grad()
def predict_head_probs(head: nn.Module, x: np.ndarray) -> np.ndarray:
    head.eval()
    logits = head(torch.from_numpy(x).float())
    return torch.softmax(logits, dim=1)[:, 1].numpy()


def fit_feature_branch(
    x_hc_tr: np.ndarray,
    x_deep_tr: np.ndarray,
    y_tr: np.ndarray,
    x_hc_ev: np.ndarray,
    x_deep_ev: np.ndarray,
    mode: str = "fused",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit StandardScaler + PCA + LogisticRegression strictly on training fold."""
    hc_scaler = StandardScaler()
    hc_pca = PCA(n_components=min(64, x_hc_tr.shape[0] - 1, x_hc_tr.shape[1]), random_state=SEED)

    deep_scaler = StandardScaler()
    deep_pca = PCA(n_components=min(128, x_deep_tr.shape[0] - 1, x_deep_tr.shape[1]), random_state=SEED)

    if mode == "handcrafted_only":
        z_tr = hc_pca.fit_transform(hc_scaler.fit_transform(x_hc_tr))
        z_ev = hc_pca.transform(hc_scaler.transform(x_hc_ev))
        c_val = 0.5
    elif mode == "deep_only":
        z_tr = deep_pca.fit_transform(deep_scaler.fit_transform(x_deep_tr))
        z_ev = deep_pca.transform(deep_scaler.transform(x_deep_ev))
        c_val = 0.25
    else:
        hc_tr_z = hc_pca.fit_transform(hc_scaler.fit_transform(x_hc_tr))
        hc_ev_z = hc_pca.transform(hc_scaler.transform(x_hc_ev))
        dp_tr_z = deep_pca.fit_transform(deep_scaler.fit_transform(x_deep_tr))
        dp_ev_z = deep_pca.transform(deep_scaler.transform(x_deep_ev))
        z_tr = np.concatenate([hc_tr_z, dp_tr_z], axis=1)
        z_ev = np.concatenate([hc_ev_z, dp_ev_z], axis=1)
        c_val = 0.25

    clf = LogisticRegression(C=c_val, max_iter=1000, random_state=SEED)
    clf.fit(z_tr, y_tr)
    probs = clf.predict_proba(z_ev)[:, 1]
    bundle = {
        "hc_scaler": hc_scaler,
        "hc_pca": hc_pca,
        "deep_scaler": deep_scaler,
        "deep_pca": deep_pca,
        "meta_clf": clf,
    }
    return probs, bundle


def main() -> None:
    seed_everything(SEED)
    torch.set_num_threads(min(16, torch.get_num_threads() * 2 if torch.get_num_threads() < 8 else 16))
    base_dir = Path(__file__).resolve().parent
    cfg = load_config(base_dir / "config.yaml")
    weights_dir = base_dir / cfg["paths"]["weights_dir"]
    weights_dir.mkdir(exist_ok=True)

    records = locate_dataset_images(base_dir, base_dir / cfg["paths"]["splits_csv"])
    print(f"Loaded {len(records)} dataset records matching tomato_A1_split_and_folds.csv.")

    labels = np.array([r["label"] for r in records], dtype=np.int64)
    folds = np.array([r["fold"] for r in records], dtype=np.int64)
    dev_mask = folds >= 0
    test_mask = folds == -1
    print(f"Dev (train+val): {dev_mask.sum()} | Held-out test: {test_mask.sum()}")

    # 1. Load images resized once to 256x256 (avoids keeping 1,030 full 12MP photos in RAM)
    print("Loading images (256x256) and extracting A1 handcrafted features (HOG, LBP, Gabor)...", flush=True)
    t0 = time.perf_counter()
    pil_images: list[Image.Image] = []
    hog_list, lbp_list, gabor_list, img64_list = [], [], [], []
    for idx_r, r in enumerate(records):
        with Image.open(r["path"]) as raw_img:
            img = raw_img.convert("RGB").resize((256, 256), Image.BILINEAR)
        pil_images.append(img)
        hog_list.append(extract_hog(img))
        lbp_list.append(extract_lbp(img))
        gabor_list.append(extract_gabor(img))
        arr64 = np.asarray(img.resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0
        img64_list.append(np.transpose(arr64, (2, 0, 1)))
        if (idx_r + 1) % 250 == 0:
            print(f"  Processed {idx_r + 1}/{len(records)} images ({time.perf_counter() - t0:.1f}s)", flush=True)

    x_hog = np.stack(hog_list)
    x_lbp = np.stack(lbp_list)
    x_gabor = np.stack(gabor_list)
    x_hog_lbp = np.concatenate([x_hog, x_lbp], axis=1)
    x_img64 = np.stack(img64_list)
    print(f"Handcrafted extraction finished in {time.perf_counter() - t0:.1f}s: "
          f"HOG={x_hog.shape}, LBP={x_lbp.shape}, Gabor={x_gabor.shape}")

    # 2. Train and save A1 Classical models on dev (870)
    print("Training A1 classical models on dev set...")
    classical_specs = [
        ("classical_hog_ann.joblib", x_hog, MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, early_stopping=True, random_state=SEED)),
        ("classical_hog_svm.joblib", x_hog, SVC(C=10.0, gamma=0.0001, kernel="rbf", probability=True, random_state=SEED)),
        ("classical_lbp_svm.joblib", x_lbp, SVC(C=10.0, gamma=0.01, kernel="rbf", probability=True, random_state=SEED)),
        ("classical_lbp_knn.joblib", x_lbp, KNeighborsClassifier(n_neighbors=7)),
        ("classical_gabor_svm.joblib", x_gabor, SVC(C=10.0, gamma=0.01, kernel="rbf", probability=True, random_state=SEED)),
    ]
    a1_local_metrics = {}
    for fname, feat_mat, estimator in classical_specs:
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", estimator)])
        pipe.fit(feat_mat[dev_mask], labels[dev_mask])
        joblib.dump(pipe, weights_dir / fname)
        p_test = pipe.predict_proba(feat_mat[test_mask])[:, 1]
        a1_local_metrics[fname] = compute_metrics(labels[test_mask], p_test)
        print(f"  {fname}: test acc={a1_local_metrics[fname]['accuracy']:.4f}, f1={a1_local_metrics[fname]['f1_macro']:.4f}")

    # 3. Train and save A1 Scratch CNNs on 64x64 dev images
    print("Training A1 Scratch CNNs (with and without dropout) on 64x64 dev images...")
    for use_drop, fname in [(False, "a1_cnn_no_dropout.pth"), (True, "a1_cnn_with_dropout.pth")]:
        seed_everything(SEED)
        cnn = ScratchCNN(use_dropout=use_drop, dropout_p=0.5)
        opt = torch.optim.Adam(cnn.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()
        ds = TensorDataset(torch.from_numpy(x_img64[dev_mask]), torch.from_numpy(labels[dev_mask]))
        dl = DataLoader(ds, batch_size=32, shuffle=True)
        cnn.train()
        for _ in range(15):
            for xb, yb in dl:
                opt.zero_grad()
                loss = loss_fn(cnn(xb), yb)
                loss.backward()
                opt.step()
        cnn.eval()
        with torch.no_grad():
            p_test = torch.softmax(cnn(torch.from_numpy(x_img64[test_mask])), dim=1)[:, 1].numpy()
        torch.save({"state_dict": cnn.state_dict()}, weights_dir / fname)
        a1_local_metrics[fname] = compute_metrics(labels[test_mask], p_test)
        print(f"  {fname}: test acc={a1_local_metrics[fname]['accuracy']:.4f}, f1={a1_local_metrics[fname]['f1_macro']:.4f}")

    # 4. Extract ImageNet embeddings for all 4 A2 architectures + measure CPU inference latency
    a2_cfg = cfg["classification"]["a2_models"]
    a2_keys = ["efficientnet_b0", "densenet121", "resnet50", "mobilenet_v2"]
    embeddings: dict[str, np.ndarray] = {}
    cpu_latency_ms: dict[str, float] = {}
    param_counts: dict[str, dict[str, int]] = {}

    for key in a2_keys:
        spec = a2_cfg[key]
        print(f"Extracting ImageNet embeddings for {spec['display_name']} ({spec['input_size']}px)...")
        model = build_a2_classifier(key, dropout=spec["dropout"], pretrained_backbone=True)
        model.eval()
        total_p = sum(p.numel() for p in model.parameters())
        head_p = sum(p.numel() for p in get_head_module(key, model).parameters())
        param_counts[key] = {"total_params": int(total_p), "head_trainable_params": int(head_p)}

        tfm = get_cls_transform(spec["input_size"])
        tensors = torch.stack([tfm(img) for img in pil_images])
        feats = []
        with torch.no_grad():
            for i in range(0, len(tensors), 64):
                emb = extract_pooled_features(key, model, tensors[i:i + 64])
                feats.append(emb.numpy().astype(np.float32))
        embeddings[key] = np.concatenate(feats, axis=0)

        # Measure real single-image CPU inference latency (median over 15 test images after 3 warmups)
        sample_tensors = tensors[test_mask][:18]
        with torch.no_grad():
            for i in range(3):
                _ = model(sample_tensors[i:i + 1])
            times = []
            for i in range(3, 18):
                ts = time.perf_counter()
                _ = model(sample_tensors[i:i + 1])
                times.append((time.perf_counter() - ts) * 1000.0)
        cpu_latency_ms[key] = float(np.median(times))
        print(f"  Embedding shape={embeddings[key].shape} | CPU median latency={cpu_latency_ms[key]:.1f} ms/img")

    # 5. Strict 5-Fold CV + Final Held-Out Test Evaluation for Single A2 Models
    y_dev = labels[dev_mask]
    f_dev = folds[dev_mask]
    y_test = labels[test_mask]

    oof_probs = np.zeros((dev_mask.sum(), len(a2_keys)), dtype=np.float64)
    test_probs_single = np.zeros((test_mask.sum(), len(a2_keys)), dtype=np.float64)
    single_results: dict[str, Any] = {}

    for m_idx, key in enumerate(a2_keys):
        spec = a2_cfg[key]
        x_dev = embeddings[key][dev_mask]
        x_tst = embeddings[key][test_mask]
        fold_list = []
        t_cv_total = 0.0

        for k in range(5):
            tr_idx = f_dev != k
            va_idx = f_dev == k
            head_k, tr_s = train_linear_head_pytorch(x_dev[tr_idx], y_dev[tr_idx], dropout_p=spec["dropout"])
            t_cv_total += tr_s
            p_va = predict_head_probs(head_k, x_dev[va_idx])
            oof_probs[va_idx, m_idx] = p_va
            fold_list.append(compute_metrics(y_dev[va_idx], p_va))

        # Final model trained on all 870 dev images, tested once on 160 held-out test images
        final_head, final_s = train_linear_head_pytorch(x_dev, y_dev, dropout_p=spec["dropout"])
        p_tst = predict_head_probs(final_head, x_tst)
        test_probs_single[:, m_idx] = p_tst

        # Save head checkpoint for local app
        torch.save(
            {"mode": "head_only", "model_key": key, "head_state_dict": final_head.state_dict()},
            weights_dir / spec["weight_file"],
        )

        cv_sum = cv_summary(fold_list)
        tst_sum = compute_metrics(y_test, p_tst)
        single_results[key] = {
            "name": spec["display_name"],
            "member": spec["member"],
            "input_size": spec["input_size"],
            **param_counts[key],
            "cv_train_time_s": round(t_cv_total, 2),
            "final_train_time_s": round(final_s, 2),
            "cpu_inference_ms": round(cpu_latency_ms[key], 2),
            **cv_sum,
            "test": tst_sum,
        }
        print(f"Single {spec['display_name']}: 5-fold CV={cv_sum['cv_acc_mean']:.4f}±{cv_sum['cv_acc_std']:.4f} | "
              f"Test Acc={tst_sum['accuracy']:.4f}, F1={tst_sum['f1_macro']:.4f}")

    # 6. Option 2a: Score-Level Ensemble Ablation (Strictly ZERO Test Leakage)
    # 6a. Unweighted Average (4 A2 Models)
    unw_fold_metrics = []
    unw_oof = oof_probs.mean(axis=1)
    for k in range(5):
        va_idx = f_dev == k
        unw_fold_metrics.append(compute_metrics(y_dev[va_idx], unw_oof[va_idx]))
    unw_test = test_probs_single.mean(axis=1)

    # 6b. Validation-Weighted Ensemble (Nested OOF for CV; full 870 OOF for Test)
    w_fold_metrics = []
    fold_weights_history = []
    for k in range(5):
        tr_idx = f_dev != k
        va_idx = f_dev == k
        w_k = optimize_ensemble_weights_oof(oof_probs[tr_idx], y_dev[tr_idx])
        fold_weights_history.append(w_k.tolist())
        w_fold_metrics.append(compute_metrics(y_dev[va_idx], oof_probs[va_idx] @ w_k))

    final_weights = optimize_ensemble_weights_oof(oof_probs, y_dev)
    w_test_probs = test_probs_single @ final_weights
    w_map = {k: round(float(w), 4) for k, w in zip(a2_keys, final_weights)}
    print(f"Option 2a OOF-optimized weights (zero test leakage): {w_map}")

    with open(weights_dir / cfg["option2"]["ensemble_config_file"], "w", encoding="utf-8") as f:
        json.dump({
            "method": "SLSQP_OOF_log_loss_with_uniform_L2_shrinkage",
            "optimized_on": "870_dev_OOF_probabilities_only",
            "weights": w_map,
        }, f, indent=2)

    # 6c. Top-3 Weighted Ensemble (Ablating 128px MobileNetV2)
    top3_idx = [0, 1, 2]
    top3_fold_metrics = []
    for k in range(5):
        tr_idx = f_dev != k
        va_idx = f_dev == k
        w_k3 = optimize_ensemble_weights_oof(oof_probs[tr_idx][:, top3_idx], y_dev[tr_idx])
        top3_fold_metrics.append(compute_metrics(y_dev[va_idx], oof_probs[va_idx][:, top3_idx] @ w_k3))
    w_top3 = optimize_ensemble_weights_oof(oof_probs[:, top3_idx], y_dev)
    top3_test_probs = test_probs_single[:, top3_idx] @ w_top3

    # 7. Option 2b: Feature-Level Fusion Ablation (Handcrafted vs Deep vs Fused)
    # L2-normalize each deep backbone embedding so no single backbone scale dominates
    normed_deep_parts = []
    for key in a2_keys:
        v = embeddings[key].astype(np.float64)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normed_deep_parts.append(v / norms)
    x_deep_all = np.concatenate(normed_deep_parts, axis=1)
    x_hc_all = x_hog_lbp.astype(np.float64)

    fusion_modes = {
        "handcrafted_only": "Option 2b Ablation: Handcrafted Only (HOG + LBP)",
        "deep_only": "Option 2b Ablation: Deep Embeddings Only (4 A2 Backbones)",
        "fused": "Option 2b: Feature-Level Fusion (HOG + LBP + 4 Deep Embeddings)",
    }
    fusion_results: dict[str, Any] = {}
    oof_fusion_probs = np.zeros(dev_mask.sum(), dtype=np.float64)
    test_fusion_probs = None

    for mode, label in fusion_modes.items():
        fold_m = []
        t0 = time.perf_counter()
        for k in range(5):
            tr_idx = f_dev != k
            va_idx = f_dev == k
            p_va, _ = fit_feature_branch(
                x_hc_all[dev_mask][tr_idx],
                x_deep_all[dev_mask][tr_idx],
                y_dev[tr_idx],
                x_hc_all[dev_mask][va_idx],
                x_deep_all[dev_mask][va_idx],
                mode=mode,
            )
            if mode == "fused":
                oof_fusion_probs[va_idx] = p_va
            fold_m.append(compute_metrics(y_dev[va_idx], p_va))
        cv_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        p_tst, bundle = fit_feature_branch(
            x_hc_all[dev_mask],
            x_deep_all[dev_mask],
            y_dev,
            x_hc_all[test_mask],
            x_deep_all[test_mask],
            mode=mode,
        )
        final_s = time.perf_counter() - t1

        if mode == "fused":
            test_fusion_probs = p_tst
            bundle["deep_model_order"] = a2_keys
            joblib.dump(bundle, weights_dir / cfg["option2"]["feature_fusion_file"])

        cv_sum = cv_summary(fold_m)
        tst_sum = compute_metrics(y_test, p_tst)
        fusion_results[mode] = {
            "name": label,
            "cv_time_s": round(cv_s, 2),
            "final_train_time_s": round(final_s, 2),
            **cv_sum,
            "test": tst_sum,
        }
        print(f"{label}: 5-fold CV={cv_sum['cv_acc_mean']:.4f}±{cv_sum['cv_acc_std']:.4f} | "
              f"Test Acc={tst_sum['accuracy']:.4f}, F1={tst_sum['f1_macro']:.4f}")

    # 8. Hybrid Combined Option 2 (Weighted Score Ensemble + Feature-Level Fusion)
    hybrid_fold_metrics = []
    for k in range(5):
        tr_idx = f_dev != k
        va_idx = f_dev == k
        w_k = optimize_ensemble_weights_oof(oof_probs[tr_idx], y_dev[tr_idx])
        p_score_va = oof_probs[va_idx] @ w_k
        p_hyb_va = 0.5 * p_score_va + 0.5 * oof_fusion_probs[va_idx]
        hybrid_fold_metrics.append(compute_metrics(y_dev[va_idx], p_hyb_va))
    hybrid_test_probs = 0.5 * w_test_probs + 0.5 * test_fusion_probs

    # Measure end-to-end fusion CPU latency (feature extraction + PCA + logistic head)
    t_fus = []
    bundle_loaded = joblib.load(weights_dir / cfg["option2"]["feature_fusion_file"])
    for img in pil_images[:15]:
        ts = time.perf_counter()
        hc_1 = np.concatenate([extract_hog(img), extract_lbp(img)], axis=0).reshape(1, -1)
        hc_z = bundle_loaded["hc_pca"].transform(bundle_loaded["hc_scaler"].transform(hc_1))
        dp_z = bundle_loaded["deep_pca"].transform(bundle_loaded["deep_scaler"].transform(x_deep_all[:1]))
        _ = bundle_loaded["meta_clf"].predict_proba(np.concatenate([hc_z, dp_z], axis=1))
        t_fus.append((time.perf_counter() - ts) * 1000.0)
    fusion_cpu_ms = float(np.median(t_fus))

    ensemble_total_ms = sum(cpu_latency_ms.values()) + 1.2
    results_payload = {
        "metadata": {
            "seed": SEED,
            "backbone_mode": "frozen_imagenet_head_local_cpu",
            "note": (
                "Computed locally on CPU using exact shared splits (tomato_A1_split_and_folds.csv: "
                "870 dev images across 5 stratified folds, 160 held-out test images). ImageNet backbones "
                "remained frozen locally; colab_train_export_all_weights.ipynb reproduces full unfrozen GPU fine-tuning."
            ),
            "dev_images": int(dev_mask.sum()),
            "test_images": int(test_mask.sum()),
            "zero_test_leakage": True,
        },
        "a1_local_baselines": a1_local_metrics,
        "single_models": single_results,
        "option2_ensembles": {
            "unweighted_average": {
                "name": "Option 2a Ablation: Unweighted Average (4 A2 Models)",
                "weights": {k: 0.25 for k in a2_keys},
                **cv_summary(unw_fold_metrics),
                "test": compute_metrics(y_test, unw_test),
                "cpu_inference_ms": round(ensemble_total_ms, 2),
            },
            "top3_weighted_no_mobilenet": {
                "name": "Option 2a Ablation: Top-3 Weighted (No 128px MobileNetV2)",
                "weights": {a2_keys[i]: round(float(w), 4) for i, w in zip(top3_idx, w_top3)},
                **cv_summary(top3_fold_metrics),
                "test": compute_metrics(y_test, top3_test_probs),
                "cpu_inference_ms": round(sum(cpu_latency_ms[a2_keys[i]] for i in top3_idx) + 1.0, 2),
            },
            "weighted_ensemble": {
                "name": "Option 2a: Validation-Weighted Ensemble (4 A2 Models)",
                "weights": w_map,
                **cv_summary(w_fold_metrics),
                "test": compute_metrics(y_test, w_test_probs),
                "cpu_inference_ms": round(ensemble_total_ms, 2),
            },
        },
        "option2_feature_fusion": {
            **fusion_results,
            "fusion_head_plus_hc_ms": round(fusion_cpu_ms, 2),
            "total_feature_fusion_ms": round(ensemble_total_ms + fusion_cpu_ms, 2),
        },
        "option2_hybrid": {
            "name": "Option 2 Combined: Weighted Score + Feature Fusion",
            **cv_summary(hybrid_fold_metrics),
            "test": compute_metrics(y_test, hybrid_test_probs),
            "cpu_inference_ms": round(ensemble_total_ms + fusion_cpu_ms, 2),
        },
    }

    out_json = base_dir / cfg["paths"]["option2_results"]
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    print(f"\nSaved complete Option 2 results to {out_json}")


if __name__ == "__main__":
    main()
