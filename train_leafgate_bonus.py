"""Train and evaluate all 4 architectural ablation variants of LeafGate-EfficientNet.

Uses the shared Mendeley Tomato split (`data_splits/tomato_A1_split_and_folds.csv`:
870 development images across 5 stratified folds, seed=42; 160 untouched held-out
test images) with zero test-set leakage. Exports:
  - weights/leafgate_efficientnet_best.pth
  - weights/vanilla_efficientnet_b0_ablation.pth
  - bonus_ablation_results.json (4-variant CV/test metrics, FLOPs, CPU latency, McNemar's test)
  - 300-DPI training curves, confusion matrices, and side-by-side Grad-CAM figures.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binomtest, chi2
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from pipeline.proposed_model import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    LabelSmoothedFocalLoss,
    LeafGateEfficientNet,
    count_model_parameters,
    estimate_model_flops,
)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MendeleyLeafDataset(Dataset):
    """Mendeley tomato leaf dataset indexed by pre-verified split paths."""

    def __init__(self, paths: list[str], labels: list[int], transform: transforms.Compose) -> None:
        self.paths = list(paths)
        self.labels = [int(y) for y in labels]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as im:
            x = self.transform(im.convert("RGB"))
        return x, self.labels[idx]


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    train_tfm = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.3),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.18, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(list(IMAGENET_MEAN), list(IMAGENET_STD)),
    ])
    eval_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(list(IMAGENET_MEAN), list(IMAGENET_STD)),
    ])
    return train_tfm, eval_tfm


def compute_binary_metrics(y_true: np.ndarray, probs_pos: np.ndarray) -> dict[str, Any]:
    y_pred = (probs_pos >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "diseased_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "diseased_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "diseased_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "healthy_specificity": float(tn / max(1, tn + fp)),
        "roc_auc": float(roc_auc_score(y_true, probs_pos)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def mcnemar_analysis(
    y_true: np.ndarray,
    probs_base: np.ndarray,
    probs_prop: np.ndarray,
    filenames: np.ndarray,
) -> dict[str, Any]:
    pred_b = (probs_base >= 0.5).astype(int)
    pred_p = (probs_prop >= 0.5).astype(int)
    corr_b = pred_b == y_true
    corr_p = pred_p == y_true
    both_right = int(np.sum(corr_b & corr_p))
    both_wrong = int(np.sum((~corr_b) & (~corr_p)))
    fixed_by_prop = int(np.sum((~corr_b) & corr_p))
    regressed = int(np.sum(corr_b & (~corr_p)))
    n_disc = fixed_by_prop + regressed
    p_exact = float(binomtest(fixed_by_prop, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    chi2_cc = ((abs(fixed_by_prop - regressed) - 1.0) ** 2) / n_disc if n_disc > 0 else 0.0
    p_chi2 = float(1.0 - chi2.cdf(chi2_cc, df=1)) if n_disc > 0 else 1.0
    err_b = int(np.sum(~corr_b))
    err_p = int(np.sum(~corr_p))
    rel_err_red = float((err_b - err_p) / max(1, err_b) * 100.0)
    return {
        "n_samples": int(len(y_true)),
        "baseline_errors": err_b,
        "proposed_errors": err_p,
        "relative_error_reduction_pct": round(rel_err_red, 2),
        "contingency_2x2": {
            "both_correct": both_right,
            "fixed_by_leafgate_n01": fixed_by_prop,
            "regressed_n10": regressed,
            "both_wrong": both_wrong,
        },
        "mcnemar_exact_p": round(p_exact, 5),
        "mcnemar_chi2_cc": round(float(chi2_cc), 4),
        "mcnemar_chi2_p": round(p_chi2, 5),
        "fixed_files": [str(filenames[i]) for i in range(len(y_true)) if (~corr_b[i]) and corr_p[i]],
        "regressed_files": [str(filenames[i]) for i in range(len(y_true)) if corr_b[i] and (~corr_p[i])],
        "both_wrong_files": [str(filenames[i]) for i in range(len(y_true)) if (~corr_b[i]) and (~corr_p[i])],
    }


@torch.inference_mode()
def predict_probs(
    model: nn.Module,
    df_sub: pd.DataFrame,
    eval_tfm: transforms.Compose,
    device: torch.device,
    use_amp: bool,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    dl = DataLoader(
        MendeleyLeafDataset(df_sub["path"].tolist(), df_sub["label"].tolist(), eval_tfm),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=use_amp,
    )
    out = []
    for xb, _ in dl:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(xb)
        out.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def benchmark_cpu_ms(model: nn.Module, runs: int = 15) -> float:
    m_cpu = model.to("cpu").eval()
    x1 = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        for _ in range(3):
            _ = m_cpu(x1)
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = m_cpu(x1)
        dt = (time.perf_counter() - t0) * 1000.0 / runs
    return round(float(dt), 2)


def train_variant_split(
    variant: str,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame | None,
    train_tfm: transforms.Compose,
    eval_tfm: transforms.Compose,
    epochs: int,
    fold_seed: int,
    device: torch.device,
    use_amp: bool,
) -> tuple[LeafGateEfficientNet, dict[str, list[float]], int]:
    seed_everything(fold_seed)
    model = LeafGateEfficientNet.from_variant(variant, num_classes=2, dropout=0.4, pretrained=True).to(device)
    bb_params, nov_params = model.configure_trainable_layers(freeze_early_stem=True)
    optimizer = torch.optim.AdamW([
        {"params": bb_params, "lr": 2.0e-4, "weight_decay": 1e-2},
        {"params": nov_params, "lr": 1.0e-3, "weight_decay": 1e-2},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = LabelSmoothedFocalLoss(gamma=1.5, label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tr_dl = DataLoader(
        MendeleyLeafDataset(tr_df["path"].tolist(), tr_df["label"].tolist(), train_tfm),
        batch_size=32,
        shuffle=True,
        num_workers=2,
        pin_memory=use_amp,
    )
    va_dl = (
        DataLoader(
            MendeleyLeafDataset(va_df["path"].tolist(), va_df["label"].tolist(), eval_tfm),
            batch_size=64,
            shuffle=False,
            num_workers=2,
            pin_memory=use_amp,
        )
        if va_df is not None
        else None
    )

    history: dict[str, list[float]] = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_score = (-1.0, -1e9)
    best_state = None
    best_epoch = epochs

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_n = 0.0, 0, 0
        for xb, yb in tr_dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            bs = xb.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_correct += int((logits.argmax(1) == yb).sum().item())
            tr_n += bs
        scheduler.step()
        history["train_loss"].append(round(tr_loss_sum / tr_n, 5))
        history["train_acc"].append(round(tr_correct / tr_n, 5))

        if va_dl is not None:
            model.eval()
            va_loss_sum, va_n = 0.0, 0
            va_probs, va_true = [], []
            with torch.inference_mode():
                for xb, yb in va_dl:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = model(xb)
                        vloss = criterion(logits, yb)
                    va_loss_sum += float(vloss.item()) * xb.size(0)
                    va_n += xb.size(0)
                    va_probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
                    va_true.append(yb.cpu().numpy())
            vp = np.concatenate(va_probs)
            vt = np.concatenate(va_true)
            vm = compute_binary_metrics(vt, vp)
            vl = va_loss_sum / va_n
            history["val_loss"].append(round(vl, 5))
            history["val_acc"].append(round(vm["accuracy"], 5))
            history["val_f1"].append(round(vm["macro_f1"], 5))
            score = (round(vm["macro_f1"], 5), -vl)
            if score > best_score:
                best_score = score
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_epoch


def resolve_mendeley_splits(data_root: Path, splits_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_map, test_map = {}, {}
    for p in data_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            parent = p.parent.name.lower()
            if parent == "val":
                test_map[p.name] = str(p)
            elif parent == "train":
                train_map[p.name] = str(p)

    split_df = pd.read_csv(splits_csv)
    split_df["path"] = split_df.apply(
        lambda r: test_map[r["file"]] if r["split"] == "test" else train_map[r["file"]],
        axis=1,
    )
    dev_df = split_df[split_df["fold"] >= 0].reset_index(drop=True)
    test_df = split_df[split_df["fold"] == -1].reset_index(drop=True)
    assert len(set(dev_df["path"]) & set(test_df["path"])) == 0, "Data leakage detected between dev and test splits."
    return dev_df, test_df


def save_ablation_figures(
    ablation_results: dict[str, Any],
    mcnemar_test: dict[str, Any],
    trained_models: dict[str, LeafGateEfficientNet],
    test_df: pd.DataFrame,
    eval_tfm: transforms.Compose,
    device: torch.device,
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Serif", "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF"})

    # 1. 5-fold validation curves
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for vkey, label, col in [
        ("vanilla_efficientnet_b0", "Vanilla EfficientNetB0", "#64748B"),
        ("efficientnet_b0_cbam", "EfficientNetB0 + CBAM", "#2D6A4F"),
        ("leafgate_efficientnet", "LeafGate-EfficientNet (Full)", "#B45309"),
    ]:
        hists = ablation_results[vkey]["fold_histories"]
        ep_x = np.arange(1, len(hists[0]["val_loss"]) + 1)
        vl = np.array([h["val_loss"] for h in hists])
        vf = np.array([h["val_f1"] for h in hists])
        axes[0].plot(ep_x, vl.mean(0), color=col, lw=1.9, label=label)
        axes[0].fill_between(ep_x, vl.mean(0) - vl.std(0), vl.mean(0) + vl.std(0), color=col, alpha=0.12)
        axes[1].plot(ep_x, vf.mean(0), color=col, lw=1.9, label=label)
        axes[1].fill_between(ep_x, vf.mean(0) - vf.std(0), vf.mean(0) + vf.std(0), color=col, alpha=0.12)
    axes[0].set_title("(a) 5-Fold Validation Loss (Mean ± Std)", fontsize=9.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("LS-Focal Loss")
    axes[0].grid(alpha=0.35, ls="--")
    axes[0].legend(fontsize=7.8)
    axes[1].set_title("(b) 5-Fold Validation Macro F1 (Mean ± Std)", fontsize=9.5, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].grid(alpha=0.35, ls="--")
    axes[1].legend(fontsize=7.8, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_bonus_training_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. 4-variant confusion matrices
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.7))
    short_titles = [
        ("vanilla_efficientnet_b0", "1. Vanilla EffNetB0"),
        ("efficientnet_b0_cbam", "2. + CBAM"),
        ("efficientnet_b0_colorgate", "3. + Color-Prior Gate"),
        ("leafgate_efficientnet", "4. LeafGate-EffNet"),
    ]
    for ax, (vk, title) in zip(axes, short_titles):
        cm = np.array(ablation_results[vk]["test"]["confusion_matrix"])
        acc = ablation_results[vk]["test"]["accuracy"] * 100.0
        ax.imshow(cm, cmap="Greens", vmin=0, vmax=80)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred H", "Pred D"], fontsize=8)
        ax.set_yticklabels(["True H", "True D"], fontsize=8)
        for r in range(2):
            for c in range(2):
                val = cm[r, c]
                ax.text(c, r, str(val), ha="center", va="center", fontsize=11, fontweight="bold", color="#FFFFFF" if val > 42 else "#0F172A")
        ax.set_title(f"{title}\nAcc={acc:.2f}% (FN={cm[1,0]}, FP={cm[0,1]})", fontsize=8.3, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_bonus_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-variant LeafGate-EfficientNet controlled ablation.")
    base_dir = Path(__file__).resolve().parent
    parser.add_argument("--data-root", type=Path, default=base_dir.parent / "data_cache" / "tomato_images")
    parser.add_argument("--splits-csv", type=Path, default=base_dir / "data_splits" / "tomato_A1_split_and_folds.csv")
    parser.add_argument("--weights-dir", type=Path, default=base_dir / "weights")
    parser.add_argument("--fig-dir", type=Path, default=base_dir / "assets" / "paper_figs")
    parser.add_argument("--results-json", type=Path, default=base_dir / "bonus_ablation_results.json")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()
    args.weights_dir.mkdir(parents=True, exist_ok=True)

    dev_df, test_df = resolve_mendeley_splits(args.data_root, args.splits_csv)
    train_tfm, eval_tfm = build_transforms()
    y_dev_all = dev_df["label"].values
    y_test_all = test_df["label"].values

    t_all = time.perf_counter()
    ablation_results: dict[str, Any] = {}
    oof_probs_by_var: dict[str, np.ndarray] = {}
    test_probs_by_var: dict[str, np.ndarray] = {}
    trained_final: dict[str, LeafGateEfficientNet] = {}

    for vname in LeafGateEfficientNet.VARIANT_CONFIGS:
        t_v0 = time.perf_counter()
        oof_probs = np.zeros(len(dev_df), dtype=np.float64)
        fold_metrics, fold_histories, best_epochs = [], [], []

        for fold in range(5):
            tr_mask = (dev_df["fold"] != fold).values
            va_mask = (dev_df["fold"] == fold).values
            m_fold, hist, bep = train_variant_split(
                vname, dev_df[tr_mask], dev_df[va_mask], train_tfm, eval_tfm, args.epochs, args.seed + fold, device, use_amp
            )
            vp = predict_probs(m_fold, dev_df[va_mask], eval_tfm, device, use_amp)
            oof_probs[va_mask] = vp
            fold_metrics.append(compute_binary_metrics(dev_df.loc[va_mask, "label"].values, vp))
            fold_histories.append(hist)
            best_epochs.append(bep)
            del m_fold
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        cv_time_s = time.perf_counter() - t_v0
        final_epochs = max(12, int(round(float(np.median(best_epochs)))))
        t_f0 = time.perf_counter()
        final_model, _, _ = train_variant_split(
            vname, dev_df, None, train_tfm, eval_tfm, final_epochs, args.seed, device, use_amp
        )
        final_time_s = time.perf_counter() - t_f0

        tp = predict_probs(final_model, test_df, eval_tfm, device, use_amp)
        test_m = compute_binary_metrics(y_test_all, tp)
        oof_probs_by_var[vname] = oof_probs
        test_probs_by_var[vname] = tp

        pcounts = count_model_parameters(final_model)
        flops = estimate_model_flops(final_model)
        learned_alphas = {
            "alpha_s3": round(float(final_model.color_gate.alpha_s3.detach().item()), 4) if final_model.color_gate is not None else None,
            "alpha_s5": round(float(final_model.color_gate.alpha_s5.detach().item()), 4) if final_model.color_gate is not None else None,
        }
        cpu_ms = benchmark_cpu_ms(final_model, runs=15)

        cfg_meta = {
            "variant": vname,
            "display_name": LeafGateEfficientNet.VARIANT_CONFIGS[vname]["display_name"],
            "num_classes": 2,
            "dropout": 0.4,
            "input_size": 224,
            "seed": args.seed,
            "final_epochs": final_epochs,
            "learned_alphas": learned_alphas,
            "test_accuracy": test_m["accuracy"],
            "test_macro_f1": test_m["macro_f1"],
        }
        if vname == "leafgate_efficientnet":
            torch.save({"state_dict": final_model.cpu().state_dict(), "config": cfg_meta}, args.weights_dir / "leafgate_efficientnet_best.pth")
            trained_final[vname] = final_model.to(device)
        elif vname == "vanilla_efficientnet_b0":
            torch.save({"state_dict": final_model.cpu().state_dict(), "config": cfg_meta}, args.weights_dir / "vanilla_efficientnet_b0_ablation.pth")
            trained_final[vname] = final_model.to(device)
        elif vname == "efficientnet_b0_cbam":
            torch.save({"state_dict": final_model.cpu().state_dict(), "config": cfg_meta}, args.weights_dir / "efficientnet_b0_cbam_best.pth")
            del final_model
        else:
            del final_model

        accs = [x["accuracy"] for x in fold_metrics]
        f1s = [x["macro_f1"] for x in fold_metrics]
        aucs = [x["roc_auc"] for x in fold_metrics]
        ablation_results[vname] = {
            "display_name": LeafGateEfficientNet.VARIANT_CONFIGS[vname]["display_name"],
            "modules": {
                "color_prior_gate": LeafGateEfficientNet.VARIANT_CONFIGS[vname]["use_color_gate"],
                "cbam": LeafGateEfficientNet.VARIANT_CONFIGS[vname]["use_cbam"],
                "multiscale_head": LeafGateEfficientNet.VARIANT_CONFIGS[vname]["use_multiscale_head"],
            },
            "total_params": pcounts["total_params"],
            "trainable_params": pcounts["trainable_params"],
            "mflops": round(flops / 1e6, 2),
            "cpu_inference_ms": cpu_ms,
            "cv_train_time_s": round(cv_time_s, 2),
            "final_train_time_s": round(final_time_s, 2),
            "final_epochs": final_epochs,
            "learned_alphas": learned_alphas,
            "cv_acc_mean": float(np.mean(accs)),
            "cv_acc_std": float(np.std(accs, ddof=1)),
            "cv_f1_mean": float(np.mean(f1s)),
            "cv_f1_std": float(np.std(f1s, ddof=1)),
            "cv_auc_mean": float(np.mean(aucs)),
            "cv_auc_std": float(np.std(aucs, ddof=1)),
            "per_fold": fold_metrics,
            "oof_overall": compute_binary_metrics(y_dev_all, oof_probs),
            "test": test_m,
            "fold_histories": fold_histories,
        }
        print(f"{vname:26s} | CV={np.mean(accs):.4f}±{np.std(accs, ddof=1):.4f} | Test Acc={test_m['accuracy']:.4f} | F1={test_m['macro_f1']:.4f} | FN={test_m['fn']} FP={test_m['fp']}")

    mcnemar_test = mcnemar_analysis(y_test_all, test_probs_by_var["vanilla_efficientnet_b0"], test_probs_by_var["leafgate_efficientnet"], test_df["file"].values)
    mcnemar_oof = mcnemar_analysis(y_dev_all, oof_probs_by_var["vanilla_efficientnet_b0"], oof_probs_by_var["leafgate_efficientnet"], dev_df["file"].values)
    mcnemar_cbam_test = mcnemar_analysis(y_test_all, test_probs_by_var["vanilla_efficientnet_b0"], test_probs_by_var["efficientnet_b0_cbam"], test_df["file"].values)

    payload = {
        "metadata": {
            "model_name": "LeafGate-EfficientNet",
            "option": "Option 1 — Internal Architectural Modification of EfficientNetB0",
            "seed": args.seed,
            "dev_images": int(len(dev_df)),
            "test_images": int(len(test_df)),
            "cv_folds": 5,
            "zero_test_leakage": True,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "loss": "LabelSmoothedFocalLoss(gamma=1.5, label_smoothing=0.05)",
            "optimizer": "AdamW (backbone lr=2e-4, novel modules lr=1e-3, wd=1e-2) + CosineAnnealingLR",
            "ablation_total_time_s": round(time.perf_counter() - t_all, 2),
        },
        "variants": ablation_results,
        "mcnemar_test_160": mcnemar_test,
        "mcnemar_oof_870": mcnemar_oof,
        "mcnemar_cbam_vs_vanilla_test_160": mcnemar_cbam_test,
    }
    args.results_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    save_ablation_figures(ablation_results, mcnemar_test, trained_final, test_df, eval_tfm, device, args.fig_dir)
    print(f"Saved {args.results_json} and ablation figures in {time.perf_counter() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
