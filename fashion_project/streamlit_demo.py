"""Streamlit demo visualizer for multimodal fusion (frontend only).

This demo calls a local API (/predict) to obtain prediction and
feature-dimension metadata, then visualizes a flow: Image -> ImageEmbed,
Tabular -> TabEmbed, Fusion -> Classifier.

It does NOT compute model inference locally.
"""
import io
import requests
import streamlit as st
from PIL import Image

API_URL = st.secrets.get("API_URL", "http://localhost:8000/predict")

st.set_page_config(page_title="Fusion Demo", layout="wide")

st.markdown("""
# Multimodal Fusion Demo
Upload an image and provide tabular features. The demo will call a backend API
to classify the product, and visually show how the image and tabular features
are converted into embeddings and fused for classification.
""", unsafe_allow_html=True)

with st.container():
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Upload & Inputs")
        uploaded = st.file_uploader("Upload product image", type=["jpg", "jpeg", "png"]) 
        gender = st.selectbox("Gender", ["Men", "Women", "Boys", "Girls"], index=0)
        subCategory = st.selectbox("Sub Category", ["Shoes", "Clothing", "Accessories"], index=0)
        articleType = st.text_input("Article Type", "Sneakers")
        baseColour = st.selectbox("Base Colour", ["Black", "White", "Red", "Blue"], index=0)
        season = st.selectbox("Season", ["Summer", "Fall", "Winter", "Spring"], index=1)
        usage = st.selectbox("Usage", ["Casual", "Formal", "Sports"], index=0)
        run = st.button("Classify & Visualize")

    with col2:
        st.subheader("Result & Visualization")
        result_area = st.empty()

svg_template = """
<svg width='100%' height='360' viewBox='0 0 1000 360' xmlns='http://www.w3.org/2000/svg'>
  <defs>
    <marker id='arrow' viewBox='0 0 10 10' refX='6' refY='5' markerWidth='6' markerHeight='6' orient='auto'>
      <path d='M 0 0 L 10 5 L 0 10 z' fill='#667eea' />
    </marker>
    <style>
      .box { fill:#0f1724; stroke:#667eea; stroke-width:2; rx:8; }
      .label { fill:white; font-family:Arial, sans-serif; font-size:14px; }
      .dim { fill:#9aa7ff; font-family:Arial, sans-serif; font-size:12px; }
      .highlight { fill:#7ee6a8; }
      .fused { fill:#f093fb; }
      .pulse { animation: pulse 1s infinite; }
      @keyframes pulse { 0% { opacity: 1 } 50% { opacity: 0.45 } 100% { opacity: 1 } }
    </style>
  </defs>

  <!-- Image column -->
  <rect x='40' y='40' width='160' height='160' class='box' />
  <text x='120' y='30' text-anchor='middle' class='label'>Uploaded Image</text>
  <image x='50' y='50' width='140' height='140' href='{image_data}' preserveAspectRatio='xMidYMid slice' />

  <!-- Image embed -->
  <rect x='260' y='60' width='180' height='60' class='box' />
  <text x='350' y='48' text-anchor='middle' class='label'>Image Encoder</text>
  <text x='350' y='85' text-anchor='middle' class='dim'>{img_dim}-d</text>

  <!-- Tabular embed -->
  <rect x='260' y='160' width='180' height='60' class='box' />
  <text x='350' y='148' text-anchor='middle' class='label'>Tabular MLP</text>
  <text x='350' y='185' text-anchor='middle' class='dim'>{tab_dim}-d</text>

  <!-- Arrows to fusion -->
  <line x1='440' y1='90' x2='520' y2='90' stroke='#667eea' stroke-width='3' marker-end='url(#arrow)' />
  <line x1='440' y1='190' x2='520' y2='190' stroke='#667eea' stroke-width='3' marker-end='url(#arrow)' />

  <!-- Fused vector -->
  <rect x='540' y='110' width='320' height='80' class='box fused {pulse}' />
  <text x='700' y='98' text-anchor='middle' class='label'>Fused Vector</text>
  <text x='700' y='140' text-anchor='middle' class='dim'>{fused_dim}-d</text>

  <!-- Classifier -->
  <line x1='860' y1='150' x2='920' y2='150' stroke='#667eea' stroke-width='3' marker-end='url(#arrow)' />
  <rect x='920' y='110' width='60' height='80' class='box highlight' />
  <text x='950' y='140' text-anchor='middle' class='label'>Classifier</text>
  <text x='950' y='160' text-anchor='middle' class='dim'>Prediction</text>

  <!-- Prediction badge -->
  <rect x='920' y='10' width='120' height='60' rx='8' fill='#1f2937' stroke='#7ee6a8' stroke-width='2' />
  <text x='980' y='30' text-anchor='middle' class='label'>Prediction</text>
  <text x='980' y='52' text-anchor='middle' class='label' style='font-weight:700'>{prediction} ({confidence:.1f}%)</text>
</svg>
"""


def _image_to_data_url(uploaded_file) -> str:
    if uploaded_file is None:
        # placeholder SVG data uri: small transparent
        return "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='140' height='140'></svg>"
    img = Image.open(uploaded_file).convert("RGB")
    img.thumbnail((140, 140))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    data = buf.getvalue()
    import base64

    return f"data:image/jpeg;base64,{base64.b64encode(data).decode('utf-8')}"


def call_api_and_get_result(uploaded, inputs):
    files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
    data = inputs
    try:
        r = requests.post(API_URL, files=files, data=data, timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}


def render_visual(result, uploaded):
    if result is None or "error" in result:
        st.error(result.get("error", "No response from API"))
        return

    img_dim = result.get("image_feat_dim", 128)
    tab_dim = result.get("tab_feat_dim", 128)
    fused = result.get("fused_dim", img_dim + tab_dim)
    pred = result.get("prediction", "-")
    conf = result.get("confidence", 0.0)

    svg = svg_template.format(
        image_data=_image_to_data_url(uploaded) if uploaded else "",
        img_dim=img_dim,
        tab_dim=tab_dim,
        fused_dim=fused,
        prediction=pred,
        confidence=conf,
    )

    st.components.v1.html(svg, height=380)


if run:
    if not uploaded:
        st.warning("Please upload an image before running the demo")
    else:
        with st.spinner("Calling demo API..."):
            inputs = {
                "gender": gender,
                "subCategory": subCategory,
                "articleType": articleType,
                "baseColour": baseColour,
                "season": season,
                "usage": usage,
            }
            result = call_api_and_get_result(uploaded, inputs)

        if "error" in result:
            st.error(result["error"])
        else:
            st.success(f"Predicted: {result.get('prediction')} ({result.get('confidence'):.1f}%)")
            render_visual(result, uploaded)
