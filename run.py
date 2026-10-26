#!/usr/bin/env python3
"""
run.py — One-Click Runner for TRUSTORFAKE Dual-Engine Forensic Detector.
Automatically checks dependencies, verifies weights, and launches the web application.
"""
import os
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent

BANNER = r"""
======================================================================
  TRUSTORFAKE — Dual-Engine Deepfake Forensic Detector (Group 2)
  Filter 1: MTCNN Biometric Gatekeeper (Non-human rejection)
  Engine 1: StyleGAN Specialist (99.98% Accuracy)
  Engine 2: FaceSwap Specialist (92.88% Accuracy)
======================================================================
"""

REQUIRED_PACKAGES = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("PIL", "Pillow"),
    ("cv2", "opencv-python"),
    ("facenet_pytorch", "facenet-pytorch"),
    ("multipart", "python-multipart"),
]

def check_dependencies():
    missing = []
    for import_name, pkg_name in REQUIRED_PACKAGES:
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pkg_name)

    if missing:
        print(f"[!] Paket berikut belum terinstall: {', '.join(missing)}")
        print("    Sedang menginstall dependencies dari requirements.txt...")
        import subprocess
        req_file = ROOT / "requirements.txt"
        if req_file.exists():
            cmd = [sys.executable, "-m", "pip", "install", "-r", str(req_file)]
        else:
            cmd = [sys.executable, "-m", "pip", "install"] + missing
        res = subprocess.run(cmd)
        if res.returncode != 0:
            print("[X] Gagal menginstall dependencies secara otomatis.")
            print("    Silakan jalankan manual: pip install -r requirements.txt")
            sys.exit(1)
        print("[v] Semua dependencies berhasil terinstall!\n")

def check_weights():
    w1 = ROOT / "weights" / "deepfake_resnet50_best.pt"
    w2 = ROOT / "weights" / "deepfake_resnet50_multidomain_best.pt"

    # Fallback check at root directory
    if not w1.exists() and (ROOT / "deepfake_resnet50_best.pt").exists():
        w1 = ROOT / "deepfake_resnet50_best.pt"

    if not w1.exists() or not w2.exists():
        print("[!] File bobot model belum lengkap di folder weights/:")
        if not w1.exists():
            print("    - Missing: weights/deepfake_resnet50_best.pt")
        if not w2.exists():
            print("    - Missing: weights/deepfake_resnet50_multidomain_best.pt")
        print("\n    Pastikan Anda sudah menjalankan 'git pull' untuk mengunduh model.")
        sys.exit(1)

    print(f"[v] Engine 1 Weight: {w1.name} ({w1.stat().st_size / (1024*1024):.1f} MB)")
    print(f"[v] Engine 2 Weight: {w2.name} ({w2.stat().st_size / (1024*1024):.1f} MB)")

def main():
    print(BANNER)
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print("Memeriksa kelengkapan sistem...")

    check_dependencies()
    check_weights()

    host = "127.0.0.1"
    port = 7861
    url = f"http://{host}:{port}"

    print(f"\n[+] Memulai server aplikasi di {url} ...")
    print("[+] Tekan Ctrl + C di terminal untuk menghentikan server.\n")

    # Open browser after a brief delay
    import threading
    def open_browser():
        time.sleep(1.2)
        try:
            webbrowser.open(url)
        except Exception:
            pass
    threading.Thread(target=open_browser, daemon=True).start()

    import uvicorn
    # Change working directory to project root
    os.chdir(ROOT)
    uvicorn.run("web_app:app", host=host, port=port, log_level="info")

if __name__ == "__main__":
    main()
