# #!/usr/bin/env python3
# """
# HACKATHON SETUP SCRIPT
# ======================
# Run this first to set up your environment and download datasets.
# """

import os
import subprocess
import sys

def install_packages():
    print("📦 Installing required packages...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "-q"])
    print("✅ Packages installed!")

def setup_kaggle(username: str, api_key: str):
    """Set up Kaggle API credentials."""
    os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
    cred_path = os.path.expanduser("~/.kaggle/kaggle.json")
    import json
    with open(cred_path, "w") as f:
        json.dump({"username": username, "key": api_key}, f)
    os.chmod(cred_path, 0o600)
    print(f"✅ Kaggle credentials saved to {cred_path}")

def download_datasets():
    """Download BRATS and DRIVE datasets from Kaggle."""
    os.makedirs("data/brats", exist_ok=True)
    os.makedirs("data/drive", exist_ok=True)

    print("📥 Downloading BRATS 2020 dataset (this may take a while ~5GB)...")
    os.system("kaggle datasets download -d awsaf49/brats20-dataset-training-validation -p data/brats --unzip")

    print("📥 Downloading DRIVE dataset...")
    os.system("kaggle datasets download -d andrewmvd/drive-digital-retinal-images-for-vessel-extraction -p data/drive --unzip")

    print("✅ Datasets downloaded!")
    print("   BRATS → data/brats/")
    print("   DRIVE → data/drive/")

if __name__ == "__main__":
    print("=" * 60)
    print("  MEDICAL IMAGE SEGMENTATION HACKATHON SETUP")
    print("=" * 60)

    # --- FILL THESE IN ---
    KAGGLE_USERNAME = "UserName"
    KAGGLE_API_KEY  = "key"
    # Go to kaggle.com → Account → API → Create New Token → copy credentials

    install_packages()
    setup_kaggle(KAGGLE_USERNAME, KAGGLE_API_KEY)
    download_datasets()

    print("\n🎉 Setup complete! Now run tasks in order:")
    print("   python task1_preprocessing/preprocess.py")
    print("   python task2_training/train_brats.py")
    print("   python task2_training/train_drive.py")
    print("   ... etc.")
