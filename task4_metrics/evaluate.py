"""
TASK 4: Advanced Evaluation Metrics
=====================================
BRATS:
  - Dice per class (WT, TC, ET)
  - Hausdorff95 distance
  - Sensitivity & Specificity

DRIVE:
  - Dice, Precision, Recall, F1
  - ROC-AUC & PR-AUC curves

Produces: metrics table + ROC/PR plots
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              precision_recall_curve, roc_curve,
                              confusion_matrix, f1_score)
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.transforms import Activations, AsDiscrete
from monai.data import DataLoader
from monai.inferers import sliding_window_inference
from monai.utils import set_determinism

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from task1_preprocessing.preprocess import get_brats_files, get_drive_files, get_brats_transforms, get_drive_transforms
from task2_training.train_brats import get_model as get_brats_model, BRATSDataset, CONFIG as BRATS_CONFIG
from task2_training.train_drive import get_model as get_drive_model, DRIVEDataset, CONFIG as DRIVE_CONFIG

set_determinism(seed=42)
OUTPUT_DIR = "outputs/task4"
os.makedirs(OUTPUT_DIR, exist_ok=True)

post_sigmoid = Activations(sigmoid=True)
post_pred    = AsDiscrete(threshold=0.5)


# ──────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────

def dice_score(pred, gt, smooth=1e-6):
    intersection = (pred * gt).sum()
    return (2 * intersection + smooth) / (pred.sum() + gt.sum() + smooth)


def sensitivity(pred, gt):
    """True Positive Rate = TP / (TP + FN)"""
    tp = (pred * gt).sum()
    fn = ((1 - pred) * gt).sum()
    return tp / (tp + fn + 1e-6)


def specificity(pred, gt):
    """True Negative Rate = TN / (TN + FP)"""
    tn = ((1 - pred) * (1 - gt)).sum()
    fp = (pred * (1 - gt)).sum()
    return tn / (tn + fp + 1e-6)


def hausdorff95(pred, gt):
    """95th percentile Hausdorff distance via scipy."""
    from scipy.spatial.distance import directed_hausdorff
    pred_pts = np.argwhere(pred > 0)
    gt_pts   = np.argwhere(gt > 0)
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return np.nan
    d1 = directed_hausdorff(pred_pts, gt_pts)[0]
    d2 = directed_hausdorff(gt_pts, pred_pts)[0]
    return max(d1, d2)  # symmetric


# ──────────────────────────────────────────────────────────────
# BRATS METRICS
# ──────────────────────────────────────────────────────────────

def evaluate_brats(baseline_ckpt: str, advanced_ckpt: str = None,
                   config=BRATS_CONFIG, n_samples=5):
    """Compute per-class metrics for baseline and (optionally) advanced model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files  = get_brats_files(config["DATA_DIR"])[:n_samples]
    ds     = BRATSDataset(files, get_brats_transforms(augment=False))
    loader = DataLoader(ds, batch_size=1, shuffle=False)

    class_names = ["WT (Whole Tumor)", "TC (Tumor Core)", "ET (Enhancing Tumor)"]

    results = {}

    for label, ckpt_path in [("Baseline UNet", baseline_ckpt), ("Advanced Model", advanced_ckpt)]:
        if ckpt_path is None or not os.path.exists(ckpt_path):
            print(f"  Skipping {label} — checkpoint not found: {ckpt_path}")
            continue

        ckpt  = torch.load(ckpt_path, map_location=device)
        model = get_brats_model(ckpt["config"]["MODEL_TYPE"], device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        all_dice = [[] for _ in range(3)]
        all_sens = [[] for _ in range(3)]
        all_spec = [[] for _ in range(3)]
        all_haus = [[] for _ in range(3)]

        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(device)
                labels = batch["label"].numpy()[0]   # (3, H, W, D)

                outputs = sliding_window_inference(
                    images, roi_size=config["SPATIAL_SIZE"],
                    sw_batch_size=1, predictor=model, overlap=0.5
                )
                pred = (post_sigmoid(outputs).cpu().numpy()[0] > 0.5).astype(np.float32)

                for c in range(3):
                    all_dice[c].append(dice_score(pred[c], labels[c]))
                    all_sens[c].append(sensitivity(pred[c], labels[c]))
                    all_spec[c].append(specificity(pred[c], labels[c]))
                    all_haus[c].append(hausdorff95(pred[c], labels[c]))

        results[label] = {
            **{f"Dice_{n}": np.nanmean(all_dice[i]) for i, n in enumerate(["WT", "TC", "ET"])},
            **{f"Sens_{n}": np.nanmean(all_sens[i]) for i, n in enumerate(["WT", "TC", "ET"])},
            **{f"Spec_{n}": np.nanmean(all_spec[i]) for i, n in enumerate(["WT", "TC", "ET"])},
            **{f"Haus95_{n}": np.nanmean(all_haus[i]) for i, n in enumerate(["WT", "TC", "ET"])},
        }

        print(f"\n📊 {label} Metrics:")
        for c, name in enumerate(["WT", "TC", "ET"]):
            print(f"  {name}: Dice={np.nanmean(all_dice[c]):.3f}, "
                  f"Sens={np.nanmean(all_sens[c]):.3f}, "
                  f"Spec={np.nanmean(all_spec[c]):.3f}, "
                  f"Haus95={np.nanmean(all_haus[c]):.2f}mm")

    # Save results table
    df = pd.DataFrame(results).T.round(4)
    df.to_csv(f"{OUTPUT_DIR}/brats_metrics.csv")
    print(f"\n✅ BRATS metrics saved → {OUTPUT_DIR}/brats_metrics.csv")
    return df


# ──────────────────────────────────────────────────────────────
# DRIVE METRICS + ROC/PR CURVES
# ──────────────────────────────────────────────────────────────

def evaluate_drive(baseline_ckpt: str, advanced_ckpt: str = None,
                   config=DRIVE_CONFIG, n_samples=5):
    """Compute Dice/F1/AUC metrics and plot ROC + PR curves for DRIVE."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files  = get_drive_files(config["DATA_DIR"])[:n_samples]
    ds     = DRIVEDataset(files, get_drive_transforms(augment=False, image_size=config["IMAGE_SIZE"]))
    loader = DataLoader(ds, batch_size=1, shuffle=False)

    results = {}
    roc_data = {}
    pr_data  = {}

    for label, ckpt_path in [("Baseline UNet", baseline_ckpt), ("Advanced Model", advanced_ckpt)]:
        if ckpt_path is None or not os.path.exists(ckpt_path):
            print(f"  Skipping {label} — checkpoint not found: {ckpt_path}")
            continue

        ckpt  = torch.load(ckpt_path, map_location=device)
        model = get_drive_model(ckpt["config"]["MODEL_TYPE"], device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        all_preds, all_probs, all_gt = [], [], []

        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(device)
                labels = batch["label"].numpy()[0, 0].ravel()

                outputs = model(images)
                prob = post_sigmoid(outputs).cpu().numpy()[0, 0].ravel()
                pred = (prob > 0.5).astype(np.float32)

                all_probs.extend(prob)
                all_preds.extend(pred)
                all_gt.extend(labels)

        all_gt    = np.array(all_gt)
        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)

        # Metrics
        tn, fp, fn, tp = confusion_matrix(all_gt.astype(int), all_preds.astype(int)).ravel()
        dice = dice_score(all_preds, all_gt)
        prec = tp / (tp + fp + 1e-6)
        rec  = tp / (tp + fn + 1e-6)
        f1   = 2 * prec * rec / (prec + rec + 1e-6)
        roc  = roc_auc_score(all_gt, all_probs)
        pr   = average_precision_score(all_gt, all_probs)

        results[label] = {"Dice": dice, "Precision": prec, "Recall": rec,
                           "F1": f1, "ROC-AUC": roc, "PR-AUC": pr}

        # Curve data
        fpr, tpr, _ = roc_curve(all_gt, all_probs)
        p, r, _     = precision_recall_curve(all_gt, all_probs)
        roc_data[label] = (fpr, tpr, roc)
        pr_data[label]  = (r, p, pr)

        print(f"\n📊 {label}:")
        print(f"   Dice={dice:.3f}, Prec={prec:.3f}, Rec={rec:.3f}, "
              f"F1={f1:.3f}, ROC-AUC={roc:.3f}, PR-AUC={pr:.3f}")

    # Plot ROC & PR curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("DRIVE: ROC and PR Curves", fontsize=14)

    colors = ["blue", "red", "green"]
    for i, (lbl, (fpr, tpr, auc)) in enumerate(roc_data.items()):
        ax1.plot(fpr, tpr, color=colors[i], label=f"{lbl} (AUC={auc:.3f})")
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    ax1.set_xlabel("False Positive Rate"); ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve"); ax1.legend(); ax1.grid(True, alpha=0.3)

    for i, (lbl, (r, p, ap)) in enumerate(pr_data.items()):
        ax2.plot(r, p, color=colors[i], label=f"{lbl} (AP={ap:.3f})")
    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve"); ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/drive_roc_pr.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n📈 ROC/PR curves saved → {OUTPUT_DIR}/drive_roc_pr.png")

    df = pd.DataFrame(results).T.round(4)
    df.to_csv(f"{OUTPUT_DIR}/drive_metrics.csv")
    print(f"✅ DRIVE metrics saved → {OUTPUT_DIR}/drive_metrics.csv")
    return df


def print_comparison_table(brats_df, drive_df):
    """Print a nice comparison table of all metrics."""
    print("\n" + "=" * 70)
    print("  METRICS COMPARISON TABLE")
    print("=" * 70)
    if brats_df is not None:
        print("\n🧠 BRATS 2020:")
        print(brats_df.to_string())
    if drive_df is not None:
        print("\n👁️  DRIVE:")
        print(drive_df.to_string())


if __name__ == "__main__":
    print("=" * 60)
    print("  TASK 4: Advanced Evaluation Metrics")
    print("=" * 60)

    baseline_brats = "outputs/task2/brats/unet_best.pth"
    advanced_brats = "outputs/task2/brats/attention_unet_best.pth"  # or swinunetr_best.pth

    baseline_drive = "outputs/task2/drive/unet_best.pth"
    advanced_drive = "outputs/task2/drive/attention_unet_best.pth"

    print("\n🧠 Evaluating BRATS...")
    brats_df = evaluate_brats(baseline_brats, advanced_brats)

    print("\n👁️  Evaluating DRIVE...")
    drive_df = evaluate_drive(baseline_drive, advanced_drive)

    print_comparison_table(brats_df, drive_df)
