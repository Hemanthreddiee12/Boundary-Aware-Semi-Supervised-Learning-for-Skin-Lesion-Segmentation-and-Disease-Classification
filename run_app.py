"""
MEEVS AI System - One-Click Application Launcher

Usage:
    python run_app.py

This single command launches the interactive Web Application for Skin Lesion Boundary Delineation
and 7-Class Disease Classification, automatically opening it in your default web browser.
"""

import sys
import os
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

def main():
    print("=" * 85)
    print("MEEVS: Multimodal Educational & Explainable Skin Lesion AI")
    print("=" * 85)
    print("Initializing interactive clinical decision support application...")
    
    ckpt_path = ROOT_DIR / 'semiSeg/checkpoints/proposed_10pct_mt_ba_ssl/best_model.pth'
    if not ckpt_path.exists():
        ckpt_path = ROOT_DIR / 'semiSeg/checkpoints/proposed_10pct_mt_ba_ssl/last_model.pth'
    
    if ckpt_path.exists():
        print(f"[OK] Trained MT-BA-SSL weights found: {ckpt_path.name}")
    else:
        print("[WARNING] Model checkpoint not found. Using untrained initialization.")
        
    app_file = ROOT_DIR / "app.py"
    if not app_file.exists():
        app_file = ROOT_DIR / "semiSeg/app.py"

    print(f"[OK] Launching Streamlit interface on: {app_file}")
    print("=" * 85)
    print("Opening browser at: http://localhost:8501")
    print("Press CTRL+C in this terminal to stop the application.")
    print("=" * 85)

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_file),
        "--server.headless=false",
        "--browser.gatherUsageStats=false"
    ]
    
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\nMEEVS Application stopped successfully.")

if __name__ == "__main__":
    main()
