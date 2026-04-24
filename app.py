from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.anpr.config import Paths
from src.anpr.metrics import exact_plate_match, text_similarity
from src.anpr.pipeline import ANPRPipeline

st.set_page_config(page_title="ANPR High Accuracy UI", page_icon="🚗", layout="wide")

st.title("Hybrid ANPR: Detection + OCR")
st.caption("Upload a vehicle image and get number plate predictions with confidence.")

paths = Paths()
weights_path = paths.detector_weights

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Detector confidence", min_value=0.1, max_value=0.9, value=0.25, step=0.05)
    ocr_min_conf = st.slider("OCR min confidence", min_value=0.0, max_value=0.95, value=0.2, step=0.05)
    use_gpu_ocr = st.checkbox("Use GPU for OCR (if available)", value=False)
    max_results = st.slider("Max results", min_value=1, max_value=10, value=5, step=1)
    gt_text = st.text_input("Optional ground truth plate", value="")

if not weights_path.exists():
    st.warning(
        "Detector weights not found. Train detector first using scripts/train_detector.py. "
        f"Expected: {weights_path}"
    )

uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image_bytes = uploaded.read()
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    rgb = np.array(pil_img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    pipeline = ANPRPipeline(
        weights_path,
        detector_conf=conf,
        use_gpu_ocr=use_gpu_ocr,
        ocr_min_conf=ocr_min_conf,
    )
    preds = pipeline.predict(bgr)[:max_results]
    vis_bgr = pipeline.draw_predictions(bgr, preds)
    vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)

    col1, col2 = st.columns([1.7, 1.3])
    with col1:
        st.image(vis_rgb, caption="Predictions", use_container_width=True)

    with col2:
        if preds:
            rows = [
                {
                    "plate_text": p.text,
                    "det_conf": round(p.det_confidence, 4),
                    "ocr_conf": round(p.ocr_confidence, 4),
                    "bbox": p.bbox,
                }
                for p in preds
            ]
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True)

            best = preds[0]
            st.success(f"Best plate: {best.text or 'UNKNOWN'}")

            if gt_text.strip():
                sim = text_similarity(best.text, gt_text)
                exact = exact_plate_match(best.text, gt_text)
                st.metric("Similarity", f"{sim * 100:.2f}%")
                st.write("Exact match:", "Yes" if exact else "No")
        else:
            st.error("No plate detected.")

st.markdown("---")
st.markdown(
    "**Accuracy target (80-90%) tips:** train detector with more epochs, add harder augmentations, and evaluate with scripts/evaluate.py."
)
