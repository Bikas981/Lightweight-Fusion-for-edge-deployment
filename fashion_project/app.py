"""Streamlit UI for the Fashion AI Classifier."""

import os
from typing import Dict, Tuple

import joblib
import pandas as pd
import streamlit as st
from PIL import Image
import torch
from torchvision.transforms import Compose, Resize, ToTensor, Normalize

from config import (
    MODEL_PATH,
    ENCODER_PATH,
    TABULAR_COLS,
    NUM_CLASSES,
    IMG_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MASTER_CATEGORIES,
)
from model import FusionModel
import os as _os


st.set_page_config(page_title="Fashion AI Classifier", page_icon="👗", layout="wide")

CSS = """
<style>
.stApp { background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);} 
.header-card { background: linear-gradient(135deg, #667eea, #764ba2); padding: 2rem 2.5rem; border-radius: 20px; margin-bottom: 2rem; box-shadow: 0 20px 60px rgba(102,126,234,0.4);} 
.header-card h1 { color: white; font-size: 2.5rem; font-weight: 800; margin: 0; } 
.header-card p { color: rgba(255,255,255,0.85); font-size: 1rem; margin: 0.5rem 0 0; } 
.result-card { background: linear-gradient(135deg, rgba(102,126,234,0.15), rgba(118,75,162,0.15)); border: 1px solid rgba(102,126,234,0.4); border-radius: 20px; padding: 2rem; margin-top: 1rem; } 
.predicted-label { font-size: 2.5rem; font-weight: 800; background: linear-gradient(135deg, #667eea, #f093fb); -webkit-background-clip: text; -webkit-text-fill-color: transparent; } 
.tag { display: inline-block; background: rgba(102,126,234,0.2); border: 1px solid rgba(102,126,234,0.4); border-radius: 8px; padding: 0.25rem 0.75rem; color: #a0c4ff; font-size: 0.85rem; margin: 0.2rem; } 
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #1a1a2e, #16213e); border-right: 1px solid rgba(102,126,234,0.3);} 
/* Make specific UI text elements white for better contrast */
section[data-testid="stSidebar"] *,
.stFileUploader label,
.stFileUploader p,
h1, h2, h3,
.stMarkdown p,
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: white !important;
}
/* Keep input/control text black for readability */
input,
select,
textarea,
.stSelectbox,
.stTextInput,
.stNumberInput,
.stRadio,
.stMultiSelect {
    color: black !important;
}
/* Fix sidebar selectbox dropdown: keep labels white, but dropdown text dark */
section[data-testid="stSidebar"] div[data-baseweb="select"] div {
        color: #1a1a2e !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] span {
        color: #1a1a2e !important;
}

section[data-testid="stSidebar"] input {
        color: #1a1a2e !important;
}
/* Make the prediction/input summary table text white for contrast */
.stTable td,
.stTable th,
.stMarkdown table td,
.stMarkdown table th,
[data-testid="stTable"] td,
[data-testid="stTable"] th {
    color: white !important;
}
/* Ensure markdown headings (used for Upload, Input Summary, and Probabilities) are white */
.stMarkdown h3,
.stMarkdown h4 {
    color: white !important;
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def load_model_and_encoders() -> Tuple[object, Dict]:
    """Load model and encoders from disk.

    Returns (model, encoders) or (None, None) if missing.
    """
    # Resolve files relative to this script so Streamlit can be run from any cwd
    base_dir = _os.path.dirname(_os.path.abspath(__file__))
    model_file = _os.path.join(base_dir, MODEL_PATH)
    encoder_file = _os.path.join(base_dir, ENCODER_PATH)

    if not _os.path.exists(model_file) or not _os.path.exists(encoder_file):
        return None, None

    encoders = joblib.load(encoder_file)

    # Build model with num_classes taken from saved encoder to avoid mismatch
    target_le = encoders.get("target")
    if target_le is None:
        # fallback to config constant
        num_classes = NUM_CLASSES
    else:
        num_classes = len(target_le.classes_)

    model = FusionModel(num_tabular_features=len(TABULAR_COLS), num_classes=num_classes)

    # Load checkpoint robustly: prefer exact load, fallback to non-strict
    state = torch.load(model_file, map_location="cpu")
    try:
        # state may be either state_dict or raw tensor dict
        if isinstance(state, dict) and any(k.startswith("classifier") for k in state.keys()):
            model.load_state_dict(state)
        else:
            model.load_state_dict(state)
    except RuntimeError as e:
        # Try non-strict load (will ignore size mismatches)
        try:
            model.load_state_dict(state, strict=False)
            print("Warning: loaded checkpoint with strict=False due to size mismatch:", e)
        except Exception:
            print("Failed to load model checkpoint:", e)
            return None, encoders

    model.eval()
    return model, encoders


def predict(image_file, user_inputs, model, encoders):
    """Run inference on one example and return class, confidence, and all probs."""
    transform = Compose([Resize((IMG_SIZE, IMG_SIZE)), ToTensor(), Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    img = Image.open(image_file).convert("RGB")
    img_tensor = transform(img).unsqueeze(0)

    # tabular preprocessing with fallback
    tab_encoded = []
    for col, val in zip(TABULAR_COLS, user_inputs):
        enc = encoders[col]
        # fallback to first class if unseen
        if val not in enc.classes_:
            val = enc.classes_[0]
        tab_encoded.append(int(enc.transform([val])[0]))

    tab_tensor = torch.tensor([tab_encoded], dtype=torch.float32)

    # move tensors to model device
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    img_tensor = img_tensor.to(device)
    tab_tensor = tab_tensor.to(device)

    with torch.no_grad():
        logits = model(img_tensor, tab_tensor)
        probs = torch.softmax(logits, dim=1)[0]

    pred_idx = int(probs.argmax().item())
    # use provided encoders (avoid reloading from disk) and derive num classes from encoder
    target_le = encoders.get("target")
    if target_le is not None:
        pred_class = target_le.inverse_transform([pred_idx])[0]
        num_cls = len(target_le.classes_)
    else:
        pred_class = str(pred_idx)
        num_cls = probs.shape[0]

    confidence = float(probs[pred_idx].item() * 100)
    all_probs = {target_le.inverse_transform([i])[0]: float(probs[i].item() * 100) for i in range(num_cls)}
    return pred_class, confidence, all_probs


def main():
    st.markdown(
        """
        <div class="header-card">
          <h1>👗 Fashion AI Classifier</h1>
          <p>Multimodal Product Classification — MobileNetV2 + MLP Fusion Model</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model, encoders = load_model_and_encoders()

    st.sidebar.markdown("## 🏷️ Product Metadata")
    st.sidebar.markdown("---")

    options = {}
    if encoders:
        for col in TABULAR_COLS:
            options[col] = list(encoders[col].classes_)
    else:
        for col in TABULAR_COLS:
            options[col] = ["Unknown"]

    gender = st.sidebar.selectbox("👤 Gender", options["gender"])
    subCategory = st.sidebar.selectbox("📦 Sub Category", options["subCategory"])
    articleType = st.sidebar.selectbox("👕 Article Type", options["articleType"])
    baseColour = st.sidebar.selectbox("🎨 Base Colour", options["baseColour"])
    season = st.sidebar.selectbox("🌸 Season", options["season"])
    usage = st.sidebar.selectbox("🏃 Usage", options["usage"])

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Model Info")
    st.sidebar.write("Products: 44,419")
    st.sidebar.write("Categories: 7")
    st.sidebar.write(f"Image Size: {IMG_SIZE}px")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### 📸 Upload Product Image")
        uploaded = st.file_uploader("Drop image here", type=["jpg", "jpeg", "png"])
        if uploaded:
            st.image(uploaded, use_column_width=True, caption="Uploaded Product")
            size_kb = len(uploaded.getvalue()) / 1024
            st.markdown(f"<span class=\"tag\">{uploaded.name}</span> <span class=\"tag\">{size_kb:.1f} KB</span>", unsafe_allow_html=True)

        st.markdown("---")
        predict_btn = st.button("🔍 Classify Product", use_container_width=True)

    with col2:
        st.markdown("### 🎯 Prediction Results")
        if not model:
            st.error("Run train.py first to generate model and encoders.pkl")
            return

        if predict_btn:
            if not uploaded:
                st.warning("Please upload an image first!")
            else:
                with st.spinner("Analyzing product..."):
                    user_inputs = [gender, subCategory, articleType, baseColour, season, usage]
                    pred_class, confidence, all_probs = predict(uploaded, user_inputs, model, encoders)

                st.markdown(
                    f"""
                    <div class="result-card">
                      <p style="color:#6b7280">PREDICTED CATEGORY</p>
                      <div class="predicted-label">{pred_class}</div>
                      <p style="color:#a0a8d0">Confidence: <strong style="color:#667eea">{confidence:.1f}%</strong></p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("#### 📊 All Category Probabilities")
                sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
                for cat, prob in sorted_probs:
                    cols = st.columns([0.4, 0.5, 0.1])
                    cols[0].write(cat)
                    cols[1].progress(int(prob))
                    cols[2].write(f"{prob:.1f}%")

                st.markdown("#### 📝 Input Summary")
                summary = pd.DataFrame({
                    "Feature": ["Gender", "Sub Category", "Article Type", "Base Colour", "Season", "Usage", "Prediction", "Confidence"],
                    "Value": [gender, subCategory, articleType, baseColour, season, usage, pred_class, f"{confidence:.1f}%"],
                })
                st.table(summary)


if __name__ == "__main__":
    main()
