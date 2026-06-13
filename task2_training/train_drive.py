"""
TASK 2: DRIVE Training — Baseline 2D UNet + Advanced Model
===========================================================
- Baseline: 2D UNet with DiceLoss
- Advanced: Attention UNet / DeepLabV3+ (toggle MODEL_TYPE)
- Early stopping, LR scheduler, checkpointing
"""

import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from monai.networks.nets import UNet, AttentionUnet
from monai.losses import DiceLoss, DiceCELoss
from monai.metrics import DiceMetric
from monai.data import DataLoader, decollate_batch
from monai.transforms import Activations, AsDiscrete
from monai.utils import set_determinism

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from task1_preprocessing.preprocess import get_drive_files, get_drive_transforms

set_determinism(seed=42)

CONFIG = {
    "MODEL_TYPE": "unet",         # "unet" | "attention_unet"
    "IMAGE_SIZE": (512, 512),
    "BATCH_SIZE": 4,
    "NUM_EPOCHS": 60,
    "LR": 5e-4,
    "PATIENCE": 12,
    "DATA_DIR": "data/drive/DRIVE",
    "SAVE_DIR": "outputs/task2/drive",
    "VAL_SPLIT": 0.25,
    "NUM_WORKERS": 2,
}


# ──────────────────────────────────────────────────────────────
# DRIVE DATASET
# ──────────────────────────────────────────────────────────────

class DRIVEDataset(torch.utils.data.Dataset):
    def __init__(self, data_list, transform):
        self.data_list = data_list
        self.transform = transform

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        sample = self.transform(self.data_list[idx])
        image = sample["image"].float()
        label = (sample["label"] > 0).float()  # binary: vessel=1, BG=0
        return {"image": image, "label": label}


def prepare_dataloaders(config):
    all_files = get_drive_files(config["DATA_DIR"])
    if not all_files:
        raise FileNotFoundError(f"No DRIVE data found in {config['DATA_DIR']}")

    n_val = max(1, int(len(all_files) * config["VAL_SPLIT"]))
    train_files = all_files[:-n_val]
    val_files   = all_files[-n_val:]

    train_ds = DRIVEDataset(train_files, get_drive_transforms(augment=True, image_size=config["IMAGE_SIZE"]))
    val_ds   = DRIVEDataset(val_files,   get_drive_transforms(augment=False, image_size=config["IMAGE_SIZE"]))

    train_loader = DataLoader(train_ds, batch_size=config["BATCH_SIZE"],
                              shuffle=True, num_workers=config["NUM_WORKERS"])
    val_loader   = DataLoader(val_ds, batch_size=1,
                              shuffle=False, num_workers=config["NUM_WORKERS"])

    print(f"📊 Train: {len(train_files)} | Val: {len(val_files)} images")
    return train_loader, val_loader


def get_model(model_type, device):
    if model_type == "unet":
        model = UNet(
            spatial_dims=2,
            in_channels=3,     # RGB fundus image
            out_channels=1,    # binary segmentation
            channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2),
            num_res_units=2,
        )
        print("✅ Loaded: 2D UNet (Baseline)")
    elif model_type == "attention_unet":
        model = AttentionUnet(
            spatial_dims=2,
            in_channels=3,
            out_channels=1,
            channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2),
        )
        print("✅ Loaded: 2D Attention UNet (Advanced)")
    else:
        raise ValueError(f"Unknown model: {model_type}")
    return model.to(device)


class EarlyStopping:
    def __init__(self, patience=12):
        self.patience = patience
        self.best = -np.inf
        self.counter = 0

    def step(self, val_score):
        if val_score > self.best + 1e-4:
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
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                                   patience=5, min_lr=1e-7)
    metric    = DiceMetric(include_background=False, reduction="mean")
    stopper   = EarlyStopping(patience=config["PATIENCE"])

    train_loader, val_loader = prepare_dataloaders(config)

    post_sigmoid = Activations(sigmoid=True)
    post_pred    = AsDiscrete(threshold=0.5)

    history = {"train_loss": [], "val_dice": [], "lr": []}
    best_dice = -np.inf

    print(f"\n🚀 Training {config['MODEL_TYPE'].upper()} for {config['NUM_EPOCHS']} epochs...")

    for epoch in range(config["NUM_EPOCHS"]):
        model.train()
        epoch_loss = 0.0

        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        epoch_loss /= len(train_loader)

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
        scheduler.step(val_dice)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(epoch_loss)
        history["val_dice"].append(val_dice)
        history["lr"].append(current_lr)

        print(f"Epoch {epoch+1:3d}/{config['NUM_EPOCHS']} | "
              f"Loss: {epoch_loss:.4f} | Val Dice: {val_dice:.4f} | LR: {current_lr:.2e}")

        if val_dice > best_dice:
            best_dice = val_dice
            save_path = os.path.join(config["SAVE_DIR"], f"{config['MODEL_TYPE']}_best.pth")
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "val_dice": val_dice, "config": config}, save_path)
            print(f"  💾 Saved best model (Dice={val_dice:.4f})")

        if stopper.step(val_dice):
            print(f"⏹️  Early stopping at epoch {epoch+1}")
            break

    torch.save({"model_state": model.state_dict(), "config": config},
               os.path.join(config["SAVE_DIR"], f"{config['MODEL_TYPE']}_final.pth"))

    plot_training_curves(history, config)
    return model, history


def plot_training_curves(history, config):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"DRIVE Training: {config['MODEL_TYPE'].upper()}", fontsize=14)

    ax1.plot(history["train_loss"], "b-o", markersize=3)
    ax1.set_title("Training Loss"); ax1.set_xlabel("Epoch"); ax1.grid(True, alpha=0.3)

    ax2.plot(history["val_dice"], "g-o", markersize=3)
    ax2.set_title("Validation Dice"); ax2.set_xlabel("Epoch"); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(config["SAVE_DIR"], f"{config['MODEL_TYPE']}_curves.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📈 Curves saved → {out}")


if __name__ == "__main__":
    print("=" * 60)
    print(f"  TASK 2: DRIVE Training — {CONFIG['MODEL_TYPE'].upper()}")
    print("=" * 60)
    train()
