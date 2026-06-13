#!/usr/bin/env python3
"""
MASTER RUN SCRIPT
=================
Runs all 6 tasks in sequence. Comment out tasks as needed.
"""

import subprocess
import sys
import os

def run(script, desc):
    print(f"\n{'='*60}")
    print(f"  ▶  {desc}")
    print(f"{'='*60}")
    result = subprocess.run([sys.executable, script], check=False)
    if result.returncode != 0:
        print(f"⚠️  {script} exited with errors — continuing to next task.")

if __name__ == "__main__":
    run("task1_preprocessing/preprocess.py",    "TASK 1: Preprocessing & Augmentation")
    run("task2_training/train_drive.py",         "TASK 2a: DRIVE Training (Baseline UNet)")
    run("task2_training/train_brats.py",         "TASK 2b: BRATS Training (Baseline UNet)")
    run("task3_inference/inference.py",           "TASK 3: Inference & Post-Processing")
    run("task4_metrics/evaluate.py",              "TASK 4: Advanced Metrics")
    run("task6_bonus/bonus.py",                   "TASK 6 (BONUS): Grad-CAM + Ensemble")

    print("\n✅ All tasks complete!")
    print("▶  Launch app: streamlit run task5_app/app.py")
