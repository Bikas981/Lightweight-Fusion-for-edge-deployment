import streamlit as st
import os
import io
import torch
import torchvision.transforms as T
from PIL import Image
from model import build_model
from config import MODEL_DIR

MODEL_PATH = os.path.join(MODEL_DIR, 'best_model.pth')

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, []
    ckpt = torch.load(MODEL_PATH, map_location='cpu')
    classes = ckpt.get('classes', [])
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model, classes

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

st.title('Fashion Classifier')

model, classes = load_model()
if model is None:
    st.warning(f'No trained model found at {MODEL_PATH}. Run training first.')

uploaded = st.file_uploader('Upload an image', type=['jpg', 'jpeg', 'png'])
if uploaded is not None and model is not None:
    bytes_data = uploaded.read()
    img = Image.open(io.BytesIO(bytes_data)).convert('RGB')
    st.image(img, caption='Uploaded image', use_column_width=True)
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        out = model(x)
        probs = torch.nn.functional.softmax(out, dim=1)[0]
        idx = int(probs.argmax().item())
    st.write('Prediction:', classes[idx])
    st.write('Confidence:', float(probs[idx]))
    # show top-5
    topk = torch.topk(probs, min(5, len(probs)))
    topk_vals = topk.values.tolist()
    topk_idx = topk.indices.tolist()
    st.write('Top predictions:')
    for i, v in zip(topk_idx, topk_vals):
        st.write(f"- {classes[i]}: {v:.4f}")
