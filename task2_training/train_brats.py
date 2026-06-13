"""
TASK 2: BRATS Training — Baseline 3D UNet + Advanced Model
===========================================================
- Baseline: 3D UNet with DiceLoss
- Advanced: Attention UNet / SwinUNETR (toggle MODEL_TYPE)
- Early stopping, LR scheduler, checkpointing
"""

import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from monai.networks.nets import UNet, AttentionUnet, SwinUNETR
from monai.losses import DiceLoss, DiceCELoss
from monai.metrics import DiceMetric
from monai.data import Dataset, DataLoader, decollate_batch
from monai.transforms import Activations, AsDiscrete, Compose
from monai.utils import set_determinism

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from task1_preprocessing.preprocess import get_brats_files, get_brats_transforms

set_determinism(seed=42)

# ──────────────────────────────────────────────────────────────
# CONFIG — tweak these!
# ──────────────────────────────────────────────────────────────
CONFIG = {
    "MODEL_TYPE": "unet",           # "unet" | "attention_unet" | "swinunetr"
    "SPATIAL_SIZE": (128, 128, 128),
    "BATCH_SIZE": 1,
    "NUM_EPOCHS": 2,
    "LR": 1e-4,
    "PATIENCE": 10,                  # Early stopping patience
    "DATA_DIR": "data/brats",
    "SAVE_DIR": "outputs/task2/brats",
    "VAL_SPLIT": 0.2,
    "NUM_WORKERS": 2,
}

NUM_CLASSES = 3  # WT (whole tumor), TC (tumor core), ET (enhancing tumor)


# ──────────────────────────────────────────────────────────────
# MODEL DEFINITIONS
# ──────────────────────────────────────────────────────────────

def get_model(model_type: str, device):
    if model_type == "unet":
        model = UNet(
            spatial_dims=3,
            in_channels=4,         # 4 MRI modalities
            out_channels=NUM_CLASSES,
            channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2),
            num_res_units=2,
        )
        print("✅ Loaded: 3D UNet (Baseline)")

    elif model_type == "attention_unet":
        model = AttentionUnet(
            spatial_dims=3,
            in_channels=4,
            out_channels=NUM_CLASSES,
            channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2),
        )
        print("✅ Loaded: Attention UNet (Advanced)")

    elif model_type == "swinunetr":
        model = SwinUNETR(
            img_size=CONFIG["SPATIAL_SIZE"],
            in_channels=4,
            out_channels=NUM_CLASSES,
            feature_size=24,
            use_checkpoint=True,   # saves GPU memory
        )
        print("✅ Loaded: Swin UNETR (Advanced)")

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return model.to(device)


# ──────────────────────────────────────────────────────────────
# DATA SETUP
# ──────────────────────────────────────────────────────────────

class BRATSDataset(torch.utils.data.Dataset):
    """Dataset that stacks 4 modalities into a single tensor."""
    def __init__(self, data_list, transform):
        self.data_list = data_list
        self.transform = transform

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        sample = self.transform(self.data_list[idx])
        if isinstance(sample, list):
            sample = sample[0]  # RandCropByPosNegLabel returns list

        # Stack 4 modalities → (4, H, W, D)
        image = torch.cat([
            sample["t1"], sample["t1ce"], sample["t2"], sample["flair"]
        ], dim=0)

        # Convert seg: 0=BG, 1=NCR/NET, 2=ED, 4=ET → remap to 0,1,2
        seg = sample["seg"].long()
        seg[seg == 4] = 3  # ET class
        # Binary masks for WT, TC, ET
        wt = (seg > 0).float()
        tc = ((seg == 1) | (seg == 3)).float()
        et = (seg == 3).float()
        label = torch.cat([wt, tc, et], dim=0)

        return {"image": image, "label": label}


def prepare_dataloaders(config):
    all_files = get_brats_files(config["DATA_DIR"])
    if not all_files:
        raise FileNotFoundError(f"No BRATS data found in {config['DATA_DIR']}")

    n_val = max(1, int(len(all_files) * config["VAL_SPLIT"]))
    train_files = all_files[:-n_val]
    val_files   = all_files[-n_val:]

    train_ds = BRATSDataset(train_files, get_brats_transforms(augment=True))
    val_ds   = BRATSDataset(val_files,   get_brats_transforms(augment=False))

    train_loader = DataLoader(train_ds, batch_size=config["BATCH_SIZE"],
                              shuffle=True, num_workers=config["NUM_WORKERS"])
    val_loader   = DataLoader(val_ds,   batch_size=1,
                              shuffle=False, num_workers=config["NUM_WORKERS"])

    print(f"📊 Train: {len(train_files)} | Val: {len(val_files)} patients")
    return train_loader, val_loader


# ──────────────────────────────────────────────────────────────
# TRAINING LOOP
# ──────────────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience=10, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = -np.inf
        self.counter = 0

    def step(self, val_score) -> bool:
        """Returns True if training should stop."""
        if val_score > self.best + self.min_delta:
            self.best = val_score
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def train(config=CONFIG):
    os.makedirs(config["SAVE_DIR"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")

    model     = get_model(config["MODEL_TYPE"], device)
    loss_fn   = DiceCELoss(to_onehot_y=False, sigmoid=True)
    optimizer = Adam(model.parameters(), lr=config["LR"], weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=config["NUM_EPOCHS"], eta_min=1e-6)
    metric    = DiceMetric(include_background=False, reduction="mean")
    stopper   = EarlyStopping(patience=config["PATIENCE"])

    train_loader, val_loader = prepare_dataloaders(config)

    post_sigmoid = Activations(sigmoid=True)
    post_pred    = AsDiscrete(threshold=0.5)

    history = {"train_loss": [], "val_dice": [], "lr": []}
    best_dice = -np.inf

    print(f"\n🚀 Starting training for {config['NUM_EPOCHS']} epochs...")

    for epoch in range(config["NUM_EPOCHS"]):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss    = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        epoch_loss /= len(train_loader)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # Validation
        model.eval()
        metric.reset()
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels = batch["label"].to(device)
                outputs = model(images)

                preds = [post_pred(post_sigmoid(i)) for i in decollate_batch(outputs)]
                trues = decollate_batch(labels)
                metric(y_pred=preds, y=trues)

        val_dice = metric.aggregate().item()
        metric.reset()

        history["train_loss"].append(epoch_loss)
        history["val_dice"].append(val_dice)
        history["lr"].append(current_lr)

        dt = time.time() - t0
        print(f"Epoch {epoch+1:3d}/{config['NUM_EPOCHS']} | "
              f"Loss: {epoch_loss:.4f} | Val Dice: {val_dice:.4f} | "
              f"LR: {current_lr:.2e} | {dt:.1f}s")

        # Checkpoint best model
        if val_dice > best_dice:
            best_dice = val_dice
            save_path = os.path.join(config["SAVE_DIR"],
                                     f"{config['MODEL_TYPE']}_best.pth")
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "val_dice": val_dice, "config": config}, save_path)
            print(f"  💾 Saved best model (Dice={val_dice:.4f})")

        # Early stopping
        if stopper.step(val_dice):
            print(f"⏹️  Early stopping at epoch {epoch+1} (no improvement for {config['PATIENCE']} epochs)")
            break

    # Save final model
    torch.save({"epoch": epoch, "model_state": model.state_dict(),
                "config": config}, 
               os.path.join(config["SAVE_DIR"], f"{config['MODEL_TYPE']}_final.pth"))

    plot_training_curves(history, config)
    return model, history


def plot_training_curves(history, config):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"BRATS Training: {config['MODEL_TYPE'].upper()}", fontsize=14)

    ax1.plot(history["train_loss"], "b-o", markersize=3)
    ax1.set_title("Training Loss"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("DiceCE Loss")
    ax1.grid(True, alpha=0.3)

    ax2.plot(history["val_dice"], "g-o", markersize=3)
    ax2.set_title("Validation Dice Score"); ax2.set_xlabel("Epoch"); ax2.set_ylabel("Mean Dice")
    ax2.grid(True, alpha=0.3)

    ax3.plot(history["lr"], "r-")
    ax3.set_title("Learning Rate Schedule"); ax3.set_xlabel("Epoch"); ax3.set_ylabel("LR")
    ax3.set_yscale("log"); ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(config["SAVE_DIR"], f"{config['MODEL_TYPE']}_curves.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📈 Training curves saved → {out}")


if __name__ == "__main__":
    print("=" * 60)
    print("  TASK 2: BRATS Model Training")
    print(f"  Model: {CONFIG['MODEL_TYPE'].upper()}")
    print("=" * 60)
    train()
