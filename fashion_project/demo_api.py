from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from typing import Optional
import io
import os
import joblib
import torch
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor, Normalize

from config import (
    MODEL_PATH,
    ENCODER_PATH,
    TABULAR_COLS,
    IMG_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from model import FusionModel

app = FastAPI(title="Fusion Demo API")


def _resolve(path: str) -> str:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_dir, path)


class ModelWrapper:
    def __init__(self):
        self.model = None
        self.encoders = None

    def load(self):
        model_file = _resolve(MODEL_PATH)
        enc_file = _resolve(ENCODER_PATH)
        if not os.path.exists(model_file) or not os.path.exists(enc_file):
            raise FileNotFoundError("Model or encoders not found. Run training first.")

        self.encoders = joblib.load(enc_file)
        target_le = self.encoders.get("target")
        num_classes = len(target_le.classes_) if target_le is not None else None

        self.model = FusionModel(num_tabular_features=len(TABULAR_COLS), num_classes=num_classes)
        state = torch.load(model_file, map_location="cpu")
        try:
            self.model.load_state_dict(state)
        except Exception:
            try:
                self.model.load_state_dict(state, strict=False)
            except Exception:
                pass
        self.model.eval()


WRAPPER = ModelWrapper()


def _preprocess_image(file_bytes: bytes):
    transform = Compose([Resize((IMG_SIZE, IMG_SIZE)), ToTensor(), Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return transform(img).unsqueeze(0)


def _preprocess_tabular(inputs: dict, encoders: dict):
    encoded = []
    for col in TABULAR_COLS:
        val = inputs.get(col, None)
        enc = encoders.get(col)
        if enc is None:
            encoded.append(0)
            continue
        if val not in enc.classes_:
            # fallback
            val = enc.classes_[0]
        encoded.append(int(enc.transform([val])[0]))
    return torch.tensor([encoded], dtype=torch.float32)


@app.on_event("startup")
def startup_event():
    try:
        WRAPPER.load()
        print("Model & encoders loaded for demo API")
    except Exception as e:
        print("Warning: could not load model on startup:", e)


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    gender: str = Form(...),
    subCategory: str = Form(...),
    articleType: str = Form(...),
    baseColour: str = Form(...),
    season: str = Form(...),
    usage: str = Form(...),
):
    if WRAPPER.model is None or WRAPPER.encoders is None:
        try:
            WRAPPER.load()
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    content = await file.read()
    try:
        img_tensor = _preprocess_image(content)
    except Exception as e:
        return JSONResponse({"error": f"Invalid image: {e}"}, status_code=400)

    user_inputs = {
        "gender": gender,
        "subCategory": subCategory,
        "articleType": articleType,
        "baseColour": baseColour,
        "season": season,
        "usage": usage,
    }
    tab_tensor = _preprocess_tabular(user_inputs, WRAPPER.encoders)

    # Run model inference
    with torch.no_grad():
        logits = WRAPPER.model(img_tensor, tab_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(probs.argmax().item())
        confidence = float(probs[pred_idx].item() * 100)

    target_le = WRAPPER.encoders.get("target")
    pred_class = target_le.inverse_transform([pred_idx])[0] if target_le is not None else str(pred_idx)

    # Return dims and prediction (frontend will visualize using dims)
    img_feat_dim = getattr(WRAPPER.model, "image_feat_dim", 128)
    tab_feat_dim = getattr(WRAPPER.model, "tab_feat_dim", 128)
    fused_dim = img_feat_dim + tab_feat_dim

    return {
        "prediction": pred_class,
        "confidence": confidence,
        "image_feat_dim": img_feat_dim,
        "tab_feat_dim": tab_feat_dim,
        "fused_dim": fused_dim,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("demo_api:app", host="0.0.0.0", port=8000, reload=False)
