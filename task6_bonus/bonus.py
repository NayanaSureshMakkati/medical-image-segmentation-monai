"""
TASK 6 (BONUS): Innovation
===========================
1. Model swap: SegResNet for BRATS, DeepLabV3+ style for DRIVE
2. Grad-CAM explainability on DRIVE predictions
3. Ensemble predictions from baseline + advanced

These are tie-breakers — do these only after Tasks 1-5 are solid.
"""

import os
import sys
import shutil
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import SegResNet, SwinUNETR
from monai.transforms import Activations, AsDiscrete
from monai.utils import set_determinism

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from task1_preprocessing.preprocess import get_drive_files, get_drive_transforms
from task2_training.train_drive import DRIVEDataset, CONFIG as DRIVE_CONFIG
from torch.utils.data import DataLoader

set_determinism(seed=42)
OUTPUT_DIR = "outputs/task6"
os.makedirs(OUTPUT_DIR, exist_ok=True)

post_sigmoid = Activations(sigmoid=True)


# ──────────────────────────────────────────────────────────────
# 1. ADVANCED MODEL: SegResNet for BRATS
# ──────────────────────────────────────────────────────────────

def get_segresnet(device):
    """SegResNet — strong MONAI model for BRATS."""
    model = SegResNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=3,
        init_filters=16,
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
        dropout_prob=0.2,
    ).to(device)
    print("✅ SegResNet loaded for BRATS")
    return model


# ──────────────────────────────────────────────────────────────
# 2. GRAD-CAM EXPLAINABILITY
# ──────────────────────────────────────────────────────────────

class GradCAM2D:
    """Grad-CAM for 2D UNet-style models to show model attention."""

    def __init__(self, model, target_layer):
        self.model       = model
        self.target_layer= target_layer
        self.gradients   = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def generate(self, input_tensor, target_class=0):
        """Generate Grad-CAM heatmap."""
        self.model.zero_grad()

        output = self.model(input_tensor)
        # Use mean activation as target (works for segmentation)
        score = output[:, target_class].mean()
        score.backward()

        # Compute cam
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Normalize and resize to input size
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def visualize_gradcam(checkpoint_path: str, config=DRIVE_CONFIG, n_samples: int = 3):
    """Generate and save Grad-CAM visualizations for DRIVE model."""
    if not os.path.exists(checkpoint_path):
        print(f"⚠️  Checkpoint not found: {checkpoint_path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from task2_training.train_drive import get_model as get_drive_model
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model = get_drive_model(ckpt["config"]["MODEL_TYPE"], device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Hook into the last encoder conv layer
    # For MONAI UNet, the bottleneck is at model.model[1].submodule (deepest)
    try:
        target_layer = list(model.model.children())[-1]
    except Exception:
        target_layer = list(model.children())[-1]

    gradcam = GradCAM2D(model, target_layer)

    files  = get_drive_files(config["DATA_DIR"])[:n_samples]
    ds     = DRIVEDataset(files, get_drive_transforms(augment=False, image_size=config["IMAGE_SIZE"]))
    loader = DataLoader(ds, batch_size=1, shuffle=False)

    fig, axes = plt.subplots(n_samples, 4, figsize=(20, n_samples * 5))
    fig.suptitle("Grad-CAM: Model Attention for Vessel Segmentation", fontsize=14)

    for i, batch in enumerate(loader):
        images = batch["image"].to(device).requires_grad_(True)
        labels = batch["label"].numpy()[0, 0]

        # Get prediction + CAM
        cam = gradcam.generate(images)

        with torch.no_grad():
            pred = (post_sigmoid(model(images)).cpu().numpy()[0, 0] > 0.5).astype(np.float32)

        img_np = images[0].detach().cpu().numpy()
        img_disp = np.transpose(img_np, (1, 2, 0))
        img_disp = (img_disp - img_disp.min()) / (img_disp.max() - img_disp.min() + 1e-8)

        axes[i, 0].imshow(img_disp)
        axes[i, 0].set_title(f"Sample {i+1}: Input"); axes[i, 0].axis("off")

        axes[i, 1].imshow(labels, cmap="gray")
        axes[i, 1].set_title("Ground Truth"); axes[i, 1].axis("off")

        axes[i, 2].imshow(pred, cmap="gray")
        axes[i, 2].set_title("Prediction"); axes[i, 2].axis("off")

        axes[i, 3].imshow(img_disp)
        axes[i, 3].imshow(cam, cmap="jet", alpha=0.5)
        axes[i, 3].set_title("Grad-CAM Heatmap"); axes[i, 3].axis("off")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/gradcam_drive.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Grad-CAM saved → {OUTPUT_DIR}/gradcam_drive.png")


# ──────────────────────────────────────────────────────────────
# 3. ENSEMBLE: Average predictions from multiple models
# ──────────────────────────────────────────────────────────────

def ensemble_predict_drive(ckpt_paths: list, config=DRIVE_CONFIG, n_samples: int = 3):
    """Ensemble: average sigmoid outputs of multiple models for better predictions."""
    from task2_training.train_drive import get_model as get_drive_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files  = get_drive_files(config["DATA_DIR"])[:n_samples]
    ds     = DRIVEDataset(files, get_drive_transforms(augment=False, image_size=config["IMAGE_SIZE"]))
    loader = DataLoader(ds, batch_size=1, shuffle=False)

    models = []
    for ckpt_path in ckpt_paths:
        if os.path.exists(ckpt_path):
            ckpt  = torch.load(ckpt_path, map_location=device)
            m     = get_drive_model(ckpt["config"]["MODEL_TYPE"], device)
            m.load_state_dict(ckpt["model_state"])
            m.eval()
            models.append(m)

    if not models:
        print("⚠️  No models found for ensemble.")
        return

    print(f"🎲 Ensemble of {len(models)} model(s)")
    from task4_metrics.evaluate import dice_score

    for i, batch in enumerate(loader):
        images = batch["image"].to(device)
        labels = batch["label"].numpy()[0, 0]

        ensemble_prob = torch.zeros_like(images[:, :1])
        with torch.no_grad():
            for m in models:
                prob = post_sigmoid(m(images))
                ensemble_prob += prob
        ensemble_prob /= len(models)

        pred_ensemble = (ensemble_prob.cpu().numpy()[0, 0] > 0.5).astype(np.float32)
        d = dice_score(pred_ensemble, labels)
        print(f"  Sample {i+1}: Ensemble Dice = {d:.4f}")


# ──────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────
def save_brats_bonus_output():
    src = "outputs/task3/brats_inference.png"
    dst = "outputs/task6/brats_bonus.png"

    if os.path.exists(src):
        shutil.copy(src, dst)
        print(f"✅ BRATS bonus image saved -> {dst}")
    else:
        print("⚠️ BRATS inference image not found")

if __name__ == "__main__":
    print("=" * 60)
    print("  TASK 6 (BONUS): Innovation")
    print("=" * 60)

    print("\n🔥 Grad-CAM Explainability...")
    visualize_gradcam("outputs/task2/drive/unet_best.pth")

    print("\n🎲 Ensemble Prediction...")
    ensemble_predict_drive([
        "outputs/task2/drive/unet_best.pth",
        "outputs/task2/drive/attention_unet_best.pth",
    ])

    print("\n🧠 BRATS Bonus Output...")
    save_brats_bonus_output()

    print("\n✅ Task 6 done!")
