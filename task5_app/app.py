"""
TASK 5: Interactive Demo App (Streamlit)
=========================================
Upload MRI slice or fundus image → run trained model → show overlay prediction.
Toggle: Baseline model vs Improved model.

Run with:  streamlit run task5_app/app.py
"""

import os
import sys
import numpy as np
import streamlit as st
from PIL import Image
import torch
import io
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from task2_training.train_brats import get_model as get_brats_model, CONFIG as BRATS_CONFIG
from task2_training.train_drive import get_model as get_drive_model, CONFIG as DRIVE_CONFIG
from monai.transforms import (Compose, EnsureChannelFirst, NormalizeIntensity,
                               Resize, EnsureType)
from monai.transforms import Activations, AsDiscrete

# ──────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Medical Image Segmentation Demo",
    page_icon="🏥",
    layout="wide"
)

post_sigmoid = Activations(sigmoid=True)
post_pred    = AsDiscrete(threshold=0.5)

# ──────────────────────────────────────────────────────────────
# MODEL LOADING (cached)
# ──────────────────────────────────────────────────────────────

@st.cache_resource
def load_drive_model(model_type: str, ckpt_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(ckpt_path):
        return None, device
    ckpt  = torch.load(ckpt_path, map_location=device)
    model = get_drive_model(model_type, device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, device


@st.cache_resource
def load_brats_model(model_type: str, ckpt_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(ckpt_path):
        return None, device
    ckpt  = torch.load(ckpt_path, map_location=device)
    model = get_brats_model(model_type, device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, device


# ──────────────────────────────────────────────────────────────
# INFERENCE HELPERS
# ──────────────────────────────────────────────────────────────

def preprocess_drive_image(img_array: np.ndarray, size=(512, 512)):
    """Preprocess fundus image for inference."""
    if img_array.ndim == 2:
        img_array = np.stack([img_array] * 3, axis=-1)
    elif img_array.shape[2] == 4:
        img_array = img_array[:, :, :3]

    transforms = Compose([
        EnsureChannelFirst(channel_dim=-1),  # HWC → CHW
        Resize(spatial_size=size, mode="bilinear"),
        NormalizeIntensity(nonzero=True, channel_wise=True),
        EnsureType(),
    ])
    tensor = transforms(img_array.astype(np.float32))
    return tensor.unsqueeze(0)  # (1, 3, H, W)


def run_drive_inference(model, device, img_tensor):
    with torch.no_grad():
        output = model(img_tensor.to(device))
    pred = post_sigmoid(output).cpu().numpy()[0, 0]  # (H, W)
    return pred


def create_overlay(img_rgb: np.ndarray, mask: np.ndarray,
                   color=(1, 0, 0), alpha=0.4) -> np.ndarray:
    """Overlay binary mask on RGB image."""
    img_norm = (img_rgb - img_rgb.min()) / (img_rgb.max() - img_rgb.min() + 1e-8)
    overlay  = img_norm.copy()
    for c, val in enumerate(color):
        channel = overlay[:, :, c]
        channel[mask > 0.5] = alpha * val + (1 - alpha) * channel[mask > 0.5]
        overlay[:, :, c] = channel
    return (overlay * 255).astype(np.uint8)


# ──────────────────────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────────────────────

def main():
    st.title("🏥 Medical Image Segmentation Demo")
    st.markdown("Upload a **fundus image** (DRIVE) or **MRI slice** (BRATS) to see the model's segmentation prediction.")

    # Sidebar
    st.sidebar.header("⚙️ Settings")
    task = st.sidebar.radio("Task", ["DRIVE — Retinal Vessels", "BRATS — Brain Tumor"])

    model_choice = st.sidebar.radio(
        "Model",
        ["Baseline UNet", "Improved Model (Attention UNet)"],
        help="Compare baseline vs improved model predictions."
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📁 Checkpoint Paths")
    baseline_ckpt_drive   = st.sidebar.text_input("DRIVE Baseline",  value="outputs/task2/drive/unet_best.pth")
    advanced_ckpt_drive   = st.sidebar.text_input("DRIVE Advanced",  value="outputs/task2/drive/attention_unet_best.pth")
    baseline_ckpt_brats   = st.sidebar.text_input("BRATS Baseline",  value="outputs/task2/brats/unet_best.pth")
    advanced_ckpt_brats   = st.sidebar.text_input("BRATS Advanced",  value="outputs/task2/brats/attention_unet_best.pth")

    # ─── DRIVE ───
    if "DRIVE" in task:
        st.subheader("👁️ Retinal Vessel Segmentation (DRIVE)")
        uploaded = st.file_uploader("Upload a fundus image (JPG / PNG / TIFF)", type=["jpg", "jpeg", "png", "tif", "tiff"])

        col1, col2 = st.columns(2)
        show_both  = st.checkbox("Show both models side by side", value=False)

        if uploaded:
            img = Image.open(uploaded).convert("RGB")
            img_np = np.array(img)

            col1.image(img, caption="Original Fundus Image", use_column_width=True)

            is_baseline = "Baseline" in model_choice
            ckpt = baseline_ckpt_drive if is_baseline else advanced_ckpt_drive
            mtype = "unet" if is_baseline else "attention_unet"

            model, device = load_drive_model(mtype, ckpt)

            if model is None:
                col2.warning(f"⚠️ Model checkpoint not found at: `{ckpt}`\n\nPlease train the model first (Task 2).")
            else:
                with st.spinner("🔍 Running inference..."):
                    img_tensor = preprocess_drive_image(img_np)
                    pred_mask  = run_drive_inference(model, device, img_tensor)

                    # Resize prediction back to original image size
                    from PIL import Image as PILImage
                    pred_pil  = PILImage.fromarray((pred_mask * 255).astype(np.uint8))
                    pred_pil  = pred_pil.resize((img_np.shape[1], img_np.shape[0]), PILImage.NEAREST)
                    pred_mask_full = np.array(pred_pil) / 255.0

                overlay = create_overlay(img_np, pred_mask_full, color=(1, 0, 0))
                col2.image(overlay, caption=f"{model_choice}: Vessel Prediction Overlay (red)", use_column_width=True)

                # Stats
                vessel_pct = pred_mask_full.mean() * 100
                st.info(f"🩸 **Predicted vessel coverage:** {vessel_pct:.2f}% of image area")

                # Download prediction
                pred_img = PILImage.fromarray((pred_mask_full * 255).astype(np.uint8))
                buf = io.BytesIO()
                pred_img.save(buf, format="PNG")
                st.download_button("💾 Download Mask", data=buf.getvalue(),
                                   file_name="vessel_prediction.png", mime="image/png")

    # ─── BRATS ───
    else:
        st.subheader("🧠 Brain Tumor Segmentation (BRATS)")
        st.info("Upload a single 2D MRI slice (PNG/JPG) — e.g., one axial slice extracted from a FLAIR volume.")

        uploaded = st.file_uploader("Upload MRI slice", type=["jpg", "jpeg", "png"])

        if uploaded:
            img = Image.open(uploaded).convert("L")  # grayscale
            img_np = np.array(img)

            col1, col2 = st.columns(2)
            col1.image(img, caption="MRI Slice (FLAIR)", use_column_width=True, clamp=True)

            is_baseline = "Baseline" in model_choice
            # For 2D demo of BRATS, use DRIVE-like 2D UNet on grayscale
            # (full 3D inference requires all 4 modalities; this is a 2D slice demo)
            ckpt  = baseline_ckpt_brats if is_baseline else advanced_ckpt_brats
            mtype = "unet" if is_baseline else "attention_unet"

            from task2_training.train_drive import get_model as get_2d_model
            model, device = load_drive_model(mtype, ckpt)

            if model is None:
                col2.warning(f"⚠️ Checkpoint not found: `{ckpt}`\n\nTrain BRATS model first (Task 2).")
            else:
                with st.spinner("🔍 Running inference..."):
                    # Replicate grayscale to 3 channels for the 2D model
                    img_rgb = np.stack([img_np, img_np, img_np], axis=-1)
                    img_tensor = preprocess_drive_image(img_rgb.astype(np.float32))
                    pred_mask  = run_drive_inference(model, device, img_tensor)

                    from PIL import Image as PILImage
                    pred_pil = PILImage.fromarray((pred_mask * 255).astype(np.uint8))
                    pred_pil = pred_pil.resize((img_np.shape[1], img_np.shape[0]), PILImage.NEAREST)
                    pred_mask_full = np.array(pred_pil) / 255.0

                img_rgb_full = np.stack([img_np, img_np, img_np], axis=-1)
                overlay = create_overlay(img_rgb_full, pred_mask_full, color=(1, 0.3, 0))
                col2.image(overlay, caption=f"{model_choice}: Tumor Prediction Overlay", use_column_width=True)

    st.markdown("---")
    st.markdown("**Hackathon Demo** | Tasks: Preprocessing → Training → Inference → Evaluation → App")


if __name__ == "__main__":
    main()
