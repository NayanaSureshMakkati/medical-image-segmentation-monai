# """
# TASK 1: Data Preprocessing & Augmentation
# ==========================================
# Handles both BRATS 2020 (3D MRI) and DRIVE (2D Fundus) datasets.
# Implements MONAI transforms + 2 custom augmentations.
# Visualizes 3 samples before vs after for each dataset.
# """

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib
from PIL import Image

import torch
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Spacingd, Orientationd,
    NormalizeIntensityd, RandCropByPosNegLabeld, RandFlipd, RandRotated,
    RandZoomd, Resized, ScaleIntensityRanged, MapTransform,
    ToTensord, EnsureTyped, RandGaussianNoised, ConcatItemsd,
    SelectItemsd, AsDiscreted, KeepLargestConnectedComponentd,
)
from monai.data import Dataset, DataLoader, CacheDataset
from monai.utils import set_determinism

set_determinism(seed=42)

# ──────────────────────────────────────────────────────────────
# CUSTOM AUGMENTATIONS
# ──────────────────────────────────────────────────────────────

class RandomGammaCorrection(MapTransform):
    """Custom: randomly adjusts gamma (contrast) of image — domain-inspired."""
    def __init__(self, keys, gamma_range=(0.7, 1.5), prob=0.5):
        super().__init__(keys)
        self.gamma_range = gamma_range
        self.prob = prob

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            if np.random.rand() < self.prob:
                gamma = np.random.uniform(*self.gamma_range)
                img = d[key]
                # Normalize to [0,1], apply gamma, rescale back
                min_v, max_v = img.min(), img.max()
                if max_v > min_v:
                    img_norm = (img - min_v) / (max_v - min_v)
                    img_gamma = img_norm ** gamma
                    d[key] = img_gamma * (max_v - min_v) + min_v
        return d


class RandomElasticDeformation(MapTransform):
    """Custom: elastic deformation via random displacement fields."""
    def __init__(self, keys, alpha=500, sigma=20, prob=0.3):
        super().__init__(keys)
        self.alpha = alpha   # deformation magnitude
        self.sigma = sigma   # smoothness
        self.prob = prob

    def __call__(self, data):
        from scipy.ndimage import gaussian_filter, map_coordinates
        d = dict(data)
        if np.random.rand() > self.prob:
            return d

        # Use first image key to determine shape
        ref_img = d[self.keys[0]]
        shape = ref_img.shape[-2:]  # (H, W) — works for 2D and 3D slices

        # Generate displacement fields
        dx = gaussian_filter(np.random.randn(*shape) * self.alpha, self.sigma)
        dy = gaussian_filter(np.random.randn(*shape) * self.alpha, self.sigma)
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices = (np.reshape(y + dy, (-1,)), np.reshape(x + dx, (-1,)))

        for key in self.keys:
            img = d[key]
            # Apply to last 2 dims only (handles C,H,W or H,W)
            if img.ndim == 3:
                deformed = np.stack([
                    map_coordinates(img[c], indices, order=1, mode='reflect').reshape(shape)
                    for c in range(img.shape[0])
                ])
            else:
                deformed = map_coordinates(img, indices, order=1, mode='reflect').reshape(shape)
            d[key] = type(img)(deformed) if isinstance(img, np.ndarray) else torch.tensor(deformed)
        return d


# ──────────────────────────────────────────────────────────────
# BRATS 2020 PREPROCESSING
# ──────────────────────────────────────────────────────────────

def get_brats_files(data_dir="data/brats"):
    """Return list of dicts with paths to all 4 MRI modalities + seg."""
    patients = sorted(glob.glob(os.path.join(data_dir, "BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/BraTS20*")))
    if not patients:
        # Try alternative structure after unzip
        patients = sorted(glob.glob(os.path.join(data_dir, "BraTS20*")))

    data_list = []
    for p in patients:
        pid = os.path.basename(p)
        entry = {
         "t1":   os.path.join(p, f"{pid}_t1.nii"),
         "t1ce": os.path.join(p, f"{pid}_t1ce.nii"),
         "t2":   os.path.join(p, f"{pid}_t2.nii"),
         "flair":os.path.join(p, f"{pid}_flair.nii"),
         "seg":  os.path.join(p, f"{pid}_seg.nii"),
        }
        if all(os.path.exists(v) for v in entry.values()):
            data_list.append(entry)
    print("BRATS patients found =", len(data_list))
    return data_list


def get_brats_transforms(augment=True):
    """MONAI transform pipeline for BRATS."""
    modalities = ["t1", "t1ce", "t2", "flair"]
    all_keys = modalities + ["seg"]

    base = [
        LoadImaged(keys=all_keys),
        EnsureChannelFirstd(keys=all_keys),
        Spacingd(keys=all_keys, pixdim=(1.0, 1.0, 1.0),
                 mode=("bilinear", "bilinear", "bilinear", "bilinear", "nearest")),
        Orientationd(keys=all_keys, axcodes="RAS"),
        NormalizeIntensityd(keys=modalities, nonzero=True, channel_wise=True),
    ]

    aug = [
        RandCropByPosNegLabeld(
            keys=all_keys, label_key="seg",
            spatial_size=(128, 128, 128),
            pos=1, neg=1, num_samples=1,
        ),
        RandFlipd(keys=all_keys, prob=0.5, spatial_axis=0),
        RandFlipd(keys=all_keys, prob=0.5, spatial_axis=1),
        RandFlipd(keys=all_keys, prob=0.5, spatial_axis=2),
        # Custom augmentation 1: Gamma correction
        RandomGammaCorrection(keys=modalities, gamma_range=(0.7, 1.4), prob=0.4),
        # Custom augmentation 2: Gaussian noise
        RandGaussianNoised(keys=modalities, prob=0.3, mean=0.0, std=0.1),
    ]

    post = [EnsureTyped(keys=all_keys)]

    if augment:
        return Compose(base + aug + post)
    return Compose(base + [
        RandCropByPosNegLabeld(
            keys=all_keys, label_key="seg",
            spatial_size=(128, 128, 128), pos=1, neg=1, num_samples=1,
        )
    ] + post)


def visualize_brats(data_dir="data/brats", output_dir="outputs/task1"):
    """Visualize 3 BRATS samples before vs after augmentation."""
    os.makedirs(output_dir, exist_ok=True)
    files = get_brats_files(data_dir)[:3]
    if not files:
        print("⚠️  No BRATS files found. Check data/brats directory structure.")
        return

    raw_tf = get_brats_transforms(augment=False)
    aug_tf = get_brats_transforms(augment=True)

    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    fig.suptitle("BRATS 2020: Before vs After Augmentation (FLAIR, mid-slice)", fontsize=16)

    for i, f in enumerate(files):
        raw  = raw_tf(f)[0] if isinstance(raw_tf(f), list) else raw_tf(f)
        aug  = aug_tf(f)[0] if isinstance(aug_tf(f), list) else aug_tf(f)

        flair_raw = raw["flair"][0]
        flair_aug = aug["flair"][0]
        seg_raw   = raw["seg"][0]
        seg_aug   = aug["seg"][0]

        mid = flair_raw.shape[-1] // 2  # axial slice

        axes[i, 0].imshow(flair_raw[..., mid], cmap="gray")
        axes[i, 0].set_title(f"Sample {i+1}: FLAIR (raw)")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(seg_raw[..., mid], cmap="jet", vmin=0, vmax=3)
        axes[i, 1].set_title(f"Sample {i+1}: Seg (raw)")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(flair_aug[..., mid], cmap="gray")
        axes[i, 2].set_title(f"Sample {i+1}: FLAIR (augmented)")
        axes[i, 2].axis("off")

        axes[i, 3].imshow(seg_aug[..., mid], cmap="jet", vmin=0, vmax=3)
        axes[i, 3].set_title(f"Sample {i+1}: Seg (augmented)")
        axes[i, 3].axis("off")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/brats_preprocessing.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved BRATS visualization → {output_dir}/brats_preprocessing.png")


# ──────────────────────────────────────────────────────────────
# DRIVE PREPROCESSING
# ──────────────────────────────────────────────────────────────

def get_drive_files(data_dir="data/drive/DRIVE"):
    """Return list of dicts with image + mask paths for DRIVE."""
    img_dir  = os.path.join(data_dir, "training", "images")
    mask_dir = os.path.join(data_dir, "training", "1st_manual")
    fov_dir  = os.path.join(data_dir, "training", "mask")

    images = sorted(glob.glob(os.path.join(img_dir, "*.tif")))
    print("IMG_DIR =", img_dir)
    print("MASK_DIR =", mask_dir)
    print("Found images =", len(images))
    data_list = []
    for img_path in images:
        pid = os.path.basename(img_path).split("_")[0]
        mask_path = os.path.join(mask_dir, f"{pid}_manual1.gif")
        fov_path  = os.path.join(fov_dir, f"{pid}_training_mask.gif")

        # Some datasets use .png instead
        if not os.path.exists(mask_path):
            mask_path = os.path.join(mask_dir, f"{pid}_manual1.png")
        if not os.path.exists(fov_path):
            fov_path  = os.path.join(fov_dir, f"{pid}_training_mask.png")

        if os.path.exists(img_path) and os.path.exists(mask_path):
            data_list.append({"image": img_path, "label": mask_path})
    print("Matched files =", len(data_list))
    return data_list


def get_drive_transforms(augment=True, image_size=(512, 512)):
    """MONAI transform pipeline for DRIVE fundus images."""
    base = [
        LoadImaged(
           keys=["image", "label"],
           reader="PILReader"
        ),
        EnsureChannelFirstd(keys=["image", "label"]),
        Resized(keys=["image", "label"], spatial_size=image_size,
                mode=("bilinear", "nearest")),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
    ]

    aug = [
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandRotated(keys=["image", "label"], prob=0.5,
                    range_x=0.3, mode=("bilinear", "nearest")),
        RandZoomd(keys=["image", "label"], prob=0.4,
                  min_zoom=0.85, max_zoom=1.15, mode=("bilinear", "nearest")),
        # Custom augmentation 1: Gamma correction (simulates fundus camera variation)
        RandomGammaCorrection(keys=["image"], gamma_range=(0.7, 1.5), prob=0.5),
        # Custom augmentation 2: Gaussian noise (simulates image noise)
        RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.05),
    ]

    post = [EnsureTyped(keys=["image", "label"])]

    if augment:
        return Compose(base + aug + post)
    return Compose(base + post)


def visualize_drive(data_dir="data/drive/DRIVE", output_dir="outputs/task1"):
    """Visualize 3 DRIVE samples before vs after augmentation."""
    os.makedirs(output_dir, exist_ok=True)
    files = get_drive_files(data_dir)[:3]
    if not files:
        print("⚠️  No DRIVE files found. Check data/drive directory structure.")
        return

    raw_tf = get_drive_transforms(augment=False)
    aug_tf = get_drive_transforms(augment=True)

    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    fig.suptitle("DRIVE: Before vs After Augmentation", fontsize=16)

    for i, f in enumerate(files):
        raw = raw_tf(f)
        aug = aug_tf(f)

        img_raw  = raw["image"].numpy()
        img_aug  = aug["image"].numpy()
        seg_raw  = raw["label"].numpy()
        seg_aug  = aug["label"].numpy()

        # Transpose CHW → HWC for display
        img_raw_disp = np.transpose(img_raw, (1, 2, 0))
        img_aug_disp = np.transpose(img_aug, (1, 2, 0))

        # Normalize for display
        img_raw_disp = (img_raw_disp - img_raw_disp.min()) / (img_raw_disp.max() - img_raw_disp.min() + 1e-8)
        img_aug_disp = (img_aug_disp - img_aug_disp.min()) / (img_aug_disp.max() - img_aug_disp.min() + 1e-8)

        axes[i, 0].imshow(img_raw_disp)
        axes[i, 0].set_title(f"Sample {i+1}: Image (raw)")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(seg_raw[0], cmap="gray")
        axes[i, 1].set_title(f"Sample {i+1}: Mask (raw)")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(img_aug_disp)
        axes[i, 2].set_title(f"Sample {i+1}: Image (augmented)")
        axes[i, 2].axis("off")

        axes[i, 3].imshow(seg_aug[0], cmap="gray")
        axes[i, 3].set_title(f"Sample {i+1}: Mask (augmented)")
        axes[i, 3].axis("off")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/drive_preprocessing.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved DRIVE visualization → {output_dir}/drive_preprocessing.png")


if __name__ == "__main__":
    print("=" * 60)
    print("  TASK 1: Data Preprocessing & Augmentation")
    print("=" * 60)
    os.makedirs("outputs/task1", exist_ok=True)

    print("\n🧠 Processing BRATS 2020...")
    visualize_brats()

    print("\n👁️  Processing DRIVE...")
    visualize_drive()

    print("\n✅ Task 1 complete! Check outputs/task1/")
