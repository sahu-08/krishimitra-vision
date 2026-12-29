import io
import json
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
CLASSES = json.loads((BASE_DIR / "class_names.json").read_text())
CKPT_PATH = BASE_DIR / "best_mobilenetv3_plantvillage.pth"

ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
state_dict = (
    ckpt["model_state_dict"]
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt
    else ckpt
)

model = models.mobilenet_v3_large(weights=None)
model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
model.load_state_dict(state_dict)
model.eval()

tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI(title="KrishiMitra Vision API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://krishimitra-ai-vqd4.onrender.com",
        "https://krishimitra-ai-1-xtsl.onrender.com",
    ],
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["*"],
)

SOLUTIONS = {}
sol_path = BASE_DIR / "solutions.json"
if sol_path.exists():
    SOLUTIONS = json.loads(sol_path.read_text())


@app.get("/")
def health():
    return {"status": "ok", "classes": len(CLASSES)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    x = tfm(img).unsqueeze(0)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]

    vals, idxs = torch.topk(probs, k=3)
    top_3 = [
        {"label": CLASSES[i], "confidence": round(float(v), 4)}
        for v, i in zip(vals, idxs)
    ]
    best = top_3[0]
    status = "confident" if best["confidence"] >= 0.60 else "uncertain"

    return {
        "filename": file.filename,
        "prediction": best["label"],
        "confidence": best["confidence"],
        "status": status,
        "top_3": top_3,
        "solution": SOLUTIONS.get(best["label"]),
    }
