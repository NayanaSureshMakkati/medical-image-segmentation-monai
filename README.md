# 🏥 Medical Image Segmentation Hackathon

Full solution covering **BRATS 2020** (brain tumor) and **DRIVE** (retinal vessels) — Tasks 1–6.

---

## 📁 Project Structure

```
hackathon/
├── setup.py                        ← Run this first (install + download data)
├── requirements.txt
├── run_all.py                      ← Run everything in sequence
│
├── task1_preprocessing/
│   └── preprocess.py               ← MONAI transforms + 2 custom augmentations
│
├── task2_training/
│   ├── train_brats.py              ← 3D UNet / Attention UNet / SwinUNETR
│   └── train_drive.py              ← 2D UNet / Attention UNet
│
├── task3_inference/
│   └── inference.py                ← Sliding window + post-processing
│
├── task4_metrics/
│   └── evaluate.py                 ← Dice/Hausdorff/ROC-AUC/PR-AUC
│
├── task5_app/
│   └── app.py                      ← Streamlit app with model toggle
│
└── task6_bonus/
    └── bonus.py                    ← Grad-CAM + Ensemble + SegResNet
```

---

## ⚡ Quick Start

### Step 1 — Get Kaggle API Key
1. Go to https://www.kaggle.com → Account → API → **Create New Token**
2. You'll download `kaggle.json` with your username + key

### Step 2 — Setup
Edit `setup.py` with your Kaggle credentials, then:
```bash
python setup.py
```
This installs packages and downloads both datasets.

### Step 3 — Run Tasks
```bash
# Run all tasks in sequence:
python run_all.py

# OR run individually:
python task1_preprocessing/preprocess.py
python task2_training/train_drive.py
python task2_training/train_brats.py
python task3_inference/inference.py
python task4_metrics/evaluate.py
python task6_bonus/bonus.py

# Launch the app:
streamlit run task5_app/app.py
```

---

## 🔧 Switching to Advanced Models (Task 2)

In `train_brats.py`, change:
```python
CONFIG = {
    "MODEL_TYPE": "attention_unet",  # or "swinunetr"
    ...
}
```

In `train_drive.py`:
```python
CONFIG = {
    "MODEL_TYPE": "attention_unet",
    ...
}
```

Run training again — it will save a separate checkpoint.

---

## 📊 What Each Task Produces

| Task | Output |
|------|--------|
| Task 1 | `outputs/task1/brats_preprocessing.png`, `drive_preprocessing.png` |
| Task 2 | `outputs/task2/brats/unet_best.pth`, `outputs/task2/drive/unet_best.pth`, training curves |
| Task 3 | `outputs/task3/brats_inference.png`, `drive_inference.png`, post-processing improvement % |
| Task 4 | `outputs/task4/brats_metrics.csv`, `drive_metrics.csv`, ROC/PR curves |
| Task 5 | Running Streamlit app on localhost:8501 |
| Task 6 | `outputs/task6/gradcam_drive.png`, ensemble dice scores |

---

## 🏆 Competitive Differentiators

| What judges check | Our approach |
|---|---|
| Augmentation strategy | Gamma correction (domain-inspired) + Elastic deformation + Gaussian noise |
| Parameter choices | `spatial_size=(128,128,128)`, `std=0.1` for noise — tuned conservatively |
| Advanced model | Attention UNet (easy GPU) or SwinUNETR (toggle) |
| Post-processing proof | Metric comparison before/after printed in Task 3 |
| Metrics interpretation | Hausdorff95 + class-wise Dice shows boundary quality |
| Innovation | **Grad-CAM explainability** + **Ensemble averaging** |

---

## 🧠 Custom Augmentations (Justification for judges)

1. **Gamma Correction** — Simulates variability in fundus camera exposure and MRI scanner gain. Improves generalization across acquisition sites.

2. **Elastic Deformation** — Mimics anatomical variability (brain shape differences, retinal curvature). Prevents overfitting to training shapes.

Both are implemented in `task1_preprocessing/preprocess.py` as MONAI-compatible `MapTransform` classes.

---

## 💡 Tips

- **Low GPU memory?** Reduce `SPATIAL_SIZE` to `(96, 96, 96)` in BRATS config
- **Fast experiment?** Use `NUM_EPOCHS=10` to test pipeline, then full run for submission
- **Colab?** Copy the whole folder to `/content/hackathon`, paths will work as-is
- **Kaggle kernel?** Set `DATA_DIR` to `/kaggle/input/brats20-dataset-training-validation/`
