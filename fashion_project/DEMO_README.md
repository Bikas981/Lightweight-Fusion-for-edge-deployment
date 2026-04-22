# Multimodal Fusion Demo (Frontend + API)

This small demo contains:

- `demo_api.py` — a FastAPI server that loads the trained `best_model.pth` and `encoders.pkl` and exposes `/predict` to classify an uploaded image + tabular features.
- `streamlit_demo.py` — a visualization-focused Streamlit frontend that calls the API and shows a flow diagram: Image → Image embedding, Tabular → Tab embedding, Fusion → Classifier.

Run instructions (local):

1. Start the API (ensure you have `best_model.pth` and `encoders.pkl` in the project root):

```bash
cd "c:\Users\pp182\ads case study\fashion_project"
python -m pip install fastapi uvicorn
python demo_api.py
```

2. In a separate terminal, start the Streamlit demo:

```bash
python -m pip install streamlit requests
streamlit run streamlit_demo.py
```

3. Open the Streamlit URL (e.g. http://localhost:8501) and try uploading an image and entering tabular values. The demo will call the API and animate the fusion flow.

Notes:
- The frontend is purely visual and calls the backend `/predict` to compute real model outputs. The SVG visualization shows feature dimensions and the final prediction, but does not display raw vectors.
- If you prefer not to run the model locally, you can mock the API by running a small HTTP server that returns a JSON payload with `prediction`, `confidence`, `image_feat_dim`, `tab_feat_dim`, and `fused_dim` keys.
