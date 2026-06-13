"""
TASK 3: Inference & Post-Processing
====================================
- BRATS: sliding window inference → morphological post-processing
- DRIVE: batch inference → connected component filtering
- Visualize GT vs prediction overlays (3 each)
- Quantify post-processing improvement
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import torch
import torch.nn.functional as F
from scipy import ndimage
from skimage import morphology, measure
from monai.inferers import sliding_window_inference
from monai.transforms import Activations, AsDiscrete
from monai.data import DataLoader
from monai.metrics import DiceMetric
from monai.utils import set_determinism

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from task1_preprocessing.preprocess import get_brats_files, get_drive_files, get_brats_transforms, get_drive_transforms
from task2_training.train_brats import get_model as get_brats_model, BRATSDataset, CONFIG as BRATS_CONFIG
from task2_training.train_drive import get_model as get_drive_model, DRIVEDataset, CONFIG as DRIVE_CONFIG

set_determinism(seed=42)

OUTPUT_DIR = "outputs/task3"
os.makedirs(OUTPUT_DIR, exist_ok=True)

post_sigmoid = Activations(sigmoid=True)
post_pred    = AsDiscrete(threshold=0.5)


# ──────────────────────────────────────────────────────────────
# POST-PROCESSING FUNCTIONS
# ──────────────────────────────────────────────────────────────

def morphological_closing_3d(pred: np.ndarray, radius: int = 2) -> np.ndarray:
    """Morphological closing to fill small holes in 3D segmentation."""
    struct = morphology.ball(radius)
    closed = np.zeros_like(pred)
    for c in range(pred.shape[0]):
        closed[c] = morphology.binary_closing(pred[c] > 0, struct).astype(np.float32)
    return closed


def connected_component_filter_3d(pred: np.ndarray, min_size: int = 100) -> np.ndarray:
    """Remove small isolated components (noise) in 3D volume."""
    filtered = np.zeros_like(pred)
    for c in range(pred.shape[0]):
        labeled = measure.label(pred[c] > 0)
        regions = measure.regionprops(labeled)
        for region in regions:
            if region.area >= min_size:
                filtered[c][labeled == region.label] = 1.0
    return filtered


def connected_component_filter_2d(pred: np.ndarray, min_size: int = 50) -> np.ndarray:
    """Remove small isolated components in 2D segmentation."""
    labeled = measure.label(pred > 0)
    filtered = np.zeros_like(pred)
    regions = measure.regionprops(labeled)
    for region in regions:
        if region.area >= min_size:
            filtered[labeled == region.label] = 1.0
    return filtered


def morphological_thinning_2d(pred: np.ndarray) -> np.ndarray:
    """Skeletonize predictions — useful for thin vessel structures."""
    return morphology.skeletonize(pred > 0).astype(np.float32)


# ──────────────────────────────────────────────────────────────
# BRATS INFERENCE
# ──────────────────────────────────────────────────────────────

def infer_brats(checkpoint_path: str, config=BRATS_CONFIG, n_samples: int = 3):
    if not os.path.exists(checkpoint_path):
        print(f"⚠️  Checkpoint not found: {checkpoint_path}. Train first!")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt   = torch.load(checkpoint_path, map_location=device)
    model  = get_brats_model(config["MODEL_TYPE"], device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    files  = get_brats_files(config["DATA_DIR"])[:n_samples]
    ds     = BRATSDataset(files, get_brats_transforms(augment=False))
    loader = DataLoader(ds, batch_size=1, shuffle=False)

    metric_raw  = DiceMetric(include_background=False, reduction="mean")
    metric_post = DiceMetric(include_background=False, reduction="mean")

    fig, axes = plt.subplots(n_samples, 4, figsize=(20, n_samples * 5))
    fig.suptitle("BRATS: GT vs Prediction vs Post-processed", fontsize=14)

    for i, batch in enumerate(loader):
        images = batch["image"].to(device)
        labels = batch["label"]

        with torch.no_grad():
            # Sliding window inference
            outputs = sliding_window_inference(
                images, roi_size=config["SPATIAL_SIZE"],
                sw_batch_size=1, predictor=model, overlap=0.5
            )

        pred_sigmoid = post_sigmoid(outputs).cpu().numpy()[0]  # (3, H, W, D)
        pred_binary  = (pred_sigmoid > 0.5).astype(np.float32)
        gt_np        = labels.numpy()[0]

        # Post-processing: morphological closing + component filtering
        pred_post = morphological_closing_3d(pred_binary, radius=2)
        pred_post = connected_component_filter_3d(pred_post, min_size=100)

        # Compute Dice before/after
        pred_t  = torch.tensor(pred_binary[None]).to(device)
        post_t  = torch.tensor(pred_post[None]).to(device)
        label_t = labels.to(device)

        metric_raw(y_pred=[pred_t[0]], y=[label_t[0]])
        metric_post(y_pred=[post_t[0]], y=[label_t[0]])

        # Visualize middle axial slice
        mid = gt_np.shape[-1] // 2
        flair_img = images[0, 3].cpu().numpy()[..., mid]   # FLAIR channel

        axes[i, 0].imshow(flair_img, cmap="gray")
        axes[i, 0].set_title(f"Sample {i+1}: FLAIR"); axes[i, 0].axis("off")

        axes[i, 1].imshow(flair_img, cmap="gray")
        axes[i, 1].imshow(gt_np[0, :, :, mid], alpha=0.5, cmap="Reds")
        axes[i, 1].set_title("Ground Truth (WT)"); axes[i, 1].axis("off")

        axes[i, 2].imshow(flair_img, cmap="gray")
        axes[i, 2].imshow(pred_binary[0, :, :, mid], alpha=0.5, cmap="Blues")
        axes[i, 2].set_title("Raw Prediction"); axes[i, 2].axis("off")

        axes[i, 3].imshow(flair_img, cmap="gray")
        axes[i, 3].imshow(pred_post[0, :, :, mid], alpha=0.5, cmap="Greens")
        axes[i, 3].set_title("Post-processed"); axes[i, 3].axis("off")

    dice_raw  = metric_raw.aggregate().item()
    dice_post = metric_post.aggregate().item()

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/brats_inference.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n🧠 BRATS Post-Processing Results:")
    print(f"   Dice before post-processing: {dice_raw:.4f}")
    print(f"   Dice after  post-processing: {dice_post:.4f}")
    print(f"   Improvement: {(dice_post - dice_raw)*100:+.2f}%")
    print(f"   Saved → {OUTPUT_DIR}/brats_inference.png")

    return {"raw_dice": dice_raw, "post_dice": dice_post}


# ──────────────────────────────────────────────────────────────
# DRIVE INFERENCE
# ──────────────────────────────────────────────────────────────

def infer_drive(checkpoint_path: str, config=DRIVE_CONFIG, n_samples: int = 3):
    if not os.path.exists(checkpoint_path):
        print(f"⚠️  Checkpoint not found: {checkpoint_path}. Train first!")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt   = torch.load(checkpoint_path, map_location=device)
    model  = get_drive_model(config["MODEL_TYPE"], device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    files  = get_drive_files(config["DATA_DIR"])[:n_samples]
    ds     = DRIVEDataset(files, get_drive_transforms(augment=False, image_size=config["IMAGE_SIZE"]))
    loader = DataLoader(ds, batch_size=n_samples, shuffle=False)

    metric_raw  = DiceMetric(include_background=False, reduction="mean")
    metric_post = DiceMetric(include_background=False, reduction="mean")

    batch = next(iter(loader))
    images = batch["image"].to(device)
    labels = batch["label"]

    with torch.no_grad():
        outputs = model(images)

    pred_sigmoid = post_sigmoid(outputs).cpu().numpy()   # (N, 1, H, W)
    pred_binary  = (pred_sigmoid > 0.5).astype(np.float32)
    gt_np        = labels.numpy()                        # (N, 1, H, W)

    fig, axes = plt.subplots(n_samples, 4, figsize=(20, n_samples * 5))
    fig.suptitle("DRIVE: GT vs Prediction vs Post-processed", fontsize=14)

    for i in range(n_samples):
        img    = images[i].cpu().numpy()
        pred_b = pred_binary[i, 0]
        gt_b   = gt_np[i, 0]

        # Post-processing: connected component filtering to remove noise
        pred_post = connected_component_filter_2d(pred_b, min_size=50)

        # Compute metrics
        pred_t = torch.tensor(pred_binary[i:i+1]).to(device)
        post_t = torch.tensor(pred_post[None, None]).float().to(device)
        label_t = labels[i:i+1].to(device)
        metric_raw(y_pred=[pred_t[0]], y=[label_t[0]])
        metric_post(y_pred=[post_t[0]], y=[label_t[0]])

        # RGB image for display
        img_disp = np.transpose(img, (1, 2, 0))
        img_disp = (img_disp - img_disp.min()) / (img_disp.max() - img_disp.min() + 1e-8)

        axes[i, 0].imshow(img_disp); axes[i, 0].set_title(f"Sample {i+1}: Fundus Image"); axes[i, 0].axis("off")
        axes[i, 1].imshow(gt_b, cmap="gray"); axes[i, 1].set_title("Ground Truth Vessels"); axes[i, 1].axis("off")
        axes[i, 2].imshow(pred_b, cmap="gray"); axes[i, 2].set_title("Raw Prediction"); axes[i, 2].axis("off")
        axes[i, 3].imshow(pred_post, cmap="gray"); axes[i, 3].set_title("Post-processed"); axes[i, 3].axis("off")

    dice_raw  = metric_raw.aggregate().item()
    dice_post = metric_post.aggregate().item()

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/drive_inference.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n👁️  DRIVE Post-Processing Results:")
    print(f"   Dice before: {dice_raw:.4f}")
    print(f"   Dice after:  {dice_post:.4f}")
    print(f"   Improvement: {(dice_post - dice_raw)*100:+.2f}%")
    print(f"   Saved → {OUTPUT_DIR}/drive_inference.png")

    return {"raw_dice": dice_raw, "post_dice": dice_post}


if __name__ == "__main__":
    print("=" * 60)
    print("  TASK 3: Inference & Post-Processing")
    print("=" * 60)

    brats_ckpt = "outputs/task2/brats/unet_best.pth"
    drive_ckpt = "outputs/task2/drive/unet_best.pth"

    print("\n🧠 BRATS Inference...")
    infer_brats(brats_ckpt)

    print("\n👁️  DRIVE Inference...")
    infer_drive(drive_ckpt)
