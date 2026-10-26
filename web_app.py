"""
web_app.py — FastAPI backend for the TRUSTORFAKE deepfake detector UI.
Uses deepfake_resnet50_best.pt (Stage 1, trained on 140k StyleGAN/FFHQ faces).
"""
import io
import os
import sys
import time
import tempfile
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from torchvision import transforms

# ── paths ──────────────────────────────────────────────────────────────────
BASE   = Path(__file__).parent
WEIGHT = BASE / "weights" / "deepfake_resnet50_best.pt"   # Stage-1 model
HTML   = BASE / "static_ui.html"   # patched version with real API calls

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

# ── face detection (optional, graceful fallback) ────────────────────────────
try:
    from facenet_pytorch import MTCNN
    _mtcnn = MTCNN(keep_all=False, device=DEVICE, post_process=False)
    def crop_face(pil_img: Image.Image):
        boxes, _ = _mtcnn.detect(pil_img)
        if boxes is not None and len(boxes):
            x1, y1, x2, y2 = [int(v) for v in boxes[0]]
            pad = int(0.15 * max(x2-x1, y2-y1))
            w, h = pil_img.size
            x1, y1 = max(0, x1-pad), max(0, y1-pad)
            x2, y2 = min(w, x2+pad), min(h, y2+pad)
            return pil_img.crop((x1, y1, x2, y2))
        return pil_img
    print("[web_app] MTCNN face detector loaded", flush=True)
except Exception:
    def crop_face(pil_img: Image.Image):
        return pil_img
    print("[web_app] MTCNN unavailable — using full image", flush=True)

THRESHOLD   = 0.50   # image threshold
NUM_FRAMES  = 20     # frames sampled per video

# ── video helpers ────────────────────────────────────────────────────────────
def sample_frames(video_path: str, n: int = NUM_FRAMES):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 25
    total = max(total, 1)
    indices = [int(total * (i + 0.5) / n) for i in range(n)]
    frames  = []
    times   = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
            times.append(round(idx / fps, 2))
        else:
            frames.append(None)
            times.append(None)
    cap.release()
    return frames, times

def score_video(video_path: str):
    frames, times = sample_frames(video_path, NUM_FRAMES)
    scores = []
    for f in frames:
        if f is None:
            scores.append(0.5)
        else:
            face = crop_face(f)
            scores.append(infer_image(face))
    return scores, times

# ── FastAPI app ──────────────────────────────────────────────────────────────
app = FastAPI(title="TRUSTORFAKE API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── serve the custom HTML UI at root ─────────────────────────────────────────
HTML_CONTENT: str = ""
if HTML.exists():
    HTML_CONTENT = HTML.read_text(encoding="utf-8")
else:
    HTML_CONTENT = "<h1>UI file not found</h1>"

@app.get("/", response_class=HTMLResponse)
async def root():
    return HTMLResponse(content=HTML_CONTENT)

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
        face  = crop_face(pil)
        score = infer_image(face)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Inference error: {e}")

    label  = "FAKE" if score >= THRESHOLD else "REAL"
    conf   = score if label == "FAKE" else 1.0 - score
    elapsed = round(time.time() - t0, 3)

    return JSONResponse({
        "label":         label,
        "confidence":    round(conf,   4),
        "fake_prob":     round(score,  4),
        "real_prob":     round(1.0 - score, 4),
        "threshold":     THRESHOLD,
        "aggregation":   "single_image",
        "frames_analysed": 1,
        "votes":         None,
        "per_frame":     [round(score, 4)],
        "frame_times":   [None],
        "checkpoint":    WEIGHT.name,
        "elapsed_s":     elapsed,
    })

# ── /predict/video ────────────────────────────────────────────────────────────
@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...)):
    t0  = time.time()
    suf = Path(file.filename or "video.mp4").suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(suffix=suf, delete=False)
    try:
        tmp.write(await file.read())
        tmp.flush(); tmp.close()

        scores, times = score_video(tmp.name)

        fakes = sum(1 for s in scores if s >= THRESHOLD)
        reals = len(scores) - fakes
        label = "FAKE" if fakes > reals else "REAL"
        win_scores = [s for s in scores if (s >= THRESHOLD) == (label == "FAKE")]
        mean_conf  = float(np.mean(win_scores)) if win_scores else 0.5
        conf       = mean_conf if label == "FAKE" else 1.0 - mean_conf

        elapsed = round(time.time() - t0, 3)
        return JSONResponse({
            "label":           label,
            "confidence":      round(conf, 4),
            "fake_prob":       round(fakes / len(scores), 4),
            "real_prob":       round(reals / len(scores), 4),
            "threshold":       THRESHOLD,
            "aggregation":     "majority_vote",
            "frames_analysed": len(scores),
            "votes":           {"fake": fakes, "real": reals},
            "per_frame":       [round(s, 4) for s in scores],
            "frame_times":     times,
            "checkpoint":      WEIGHT.name,
            "elapsed_s":       elapsed,
        })
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Video inference error: {e}")
    finally:
        try: os.unlink(tmp.name)
        except: pass

# ── /health ───────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok", "checkpoint": WEIGHT.name, "device": str(DEVICE)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=7861, log_level="info")
