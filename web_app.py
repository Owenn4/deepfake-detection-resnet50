"""
web_app.py — FastAPI backend for the TRUSTORFAKE StyleGAN deepfake detector UI.
Uses deepfake_resnet50_best.pt (Stage 1, trained on 140k StyleGAN/FFHQ faces).
Strictly focused on static face image forensic analysis.
"""
import io
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from torchvision import transforms

# ── paths ──────────────────────────────────────────────────────────────────
BASE   = Path(__file__).parent
WEIGHT = BASE / "weights" / "deepfake_resnet50_best.pt"   # Stage-1 model
HTML   = BASE / "static_ui.html"   # Frontend UI

# ── device ─────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[web_app] device = {DEVICE}", flush=True)

# ── model loading ───────────────────────────────────────────────────────────
sys.path.insert(0, str(BASE / "src"))
from model import DeepfakeResNet50

def load_model() -> DeepfakeResNet50:
    model = DeepfakeResNet50()
    ckpt  = torch.load(WEIGHT, map_location=DEVICE, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    model.to(DEVICE).eval()
    print(f"[web_app] loaded {WEIGHT.name}", flush=True)
    return model

MODEL = load_model()

# ── preprocessing ───────────────────────────────────────────────────────────
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])

def preprocess(pil_img: Image.Image) -> torch.Tensor:
    return TRANSFORM(pil_img.convert("RGB")).unsqueeze(0).to(DEVICE)

def infer_image(pil_img: Image.Image) -> float:
    """Return FAKE probability (0..1)."""
    with torch.no_grad():
        logit = MODEL(preprocess(pil_img))
        return float(torch.sigmoid(logit).squeeze())

# ── face detection (MTCNN with fallback) ───────────────────────────────────
try:
    from facenet_pytorch import MTCNN
    _mtcnn = MTCNN(keep_all=False, device=DEVICE, post_process=False)
    def crop_face(pil_img: Image.Image):
        w, h = pil_img.size
        boxes, _ = _mtcnn.detect(pil_img)
        if boxes is not None and len(boxes):
            x1, y1, x2, y2 = [int(v) for v in boxes[0]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            pad = int(0.15 * max(x2-x1, y2-y1))
            cx1, cy1 = max(0, x1-pad), max(0, y1-pad)
            cx2, cy2 = min(w, x2+pad), min(h, y2+pad)
            return pil_img.crop((cx1, cy1, cx2, cy2)), True, [x1, y1, x2, y2], [w, h]
        return pil_img, False, None, [w, h]
    print("[web_app] MTCNN face detector loaded", flush=True)
except Exception:
    def crop_face(pil_img: Image.Image):
        return pil_img, False, None, [pil_img.size[0], pil_img.size[1]]
    print("[web_app] MTCNN unavailable — using full image", flush=True)

THRESHOLD = 0.50   # 0.5 decision threshold for StyleGAN binary classification

# ── FastAPI app ──────────────────────────────────────────────────────────────
app = FastAPI(title="TRUSTORFAKE StyleGAN Forensic API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── serve UI dynamically at root ───────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def root():
    if HTML.exists():
        return HTMLResponse(content=HTML.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>static_ui.html not found</h1>", status_code=404)

# ── /predict/image ───────────────────────────────────────────────────────────
@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    t0 = time.time()
    try:
        data = await file.read()
        pil  = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Cannot open image: {e}")

    try:
        face, detected, bbox, img_size = crop_face(pil)
        score = infer_image(face)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Inference error: {e}")

    label   = "FAKE" if score >= THRESHOLD else "REAL"
    conf    = score if label == "FAKE" else 1.0 - score
    elapsed = round(time.time() - t0, 3)

    return JSONResponse({
        "label":           label,
        "confidence":      round(conf, 4),
        "fake_prob":       round(score, 4),
        "real_prob":       round(1.0 - score, 4),
        "threshold":       THRESHOLD,
        "face_detected":   detected,
        "bbox":            bbox,
        "img_size":        img_size,
        "target_domain":   "StyleGAN vs FFHQ",
        "input_tensor":    "1x3x224x224",
        "checkpoint":      WEIGHT.name,
        "elapsed_s":       elapsed,
    })

# ── /health ───────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "checkpoint": WEIGHT.name,
        "target": "StyleGAN image detection",
        "threshold": THRESHOLD,
        "device": str(DEVICE)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=7861, log_level="info")
