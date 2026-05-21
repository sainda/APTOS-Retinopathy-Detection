"""
Diabetic Retinopathy Detection — Streamlit App
EfficientNet-B3 | APTOS 2019 | Ordinal Classification
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
from pathlib import Path

# ── Page config (must be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="DR Detection AI",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Hide auto-detected pages from sidebar (navigation is handled manually)
st.markdown("""
<style>
[data-testid="stSidebarNav"] { display: none; }
</style>
""", unsafe_allow_html=True)

# ── Load CSS ─────────────────────────────────────────────────────────────────
css_path = Path(__file__).parent / "styles" / "custom.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

# ── Imports ───────────────────────────────────────────────────────────────────
import json
import numpy as np
from PIL import Image

from config import MODEL_PATH, ASSETS, CLASS_NAMES, CLASS_COLORS, SEVERITY_INFO, IMAGE_SIZE
from utils.model_loader import load_model
from utils.preprocessing import preprocess_image
from utils.prediction import predict
from utils.gradcam import GradCAM, get_gradcam_target_layer, overlay_heatmap
from utils.visualization import prob_bar_chart

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 0.5rem;'>
        <div style='font-size:2.8rem;'>👁️</div>
        <div style='font-size:1.1rem; font-weight:700; color:#e6f1ff; margin-top:0.3rem;'>DR Detection AI</div>
        <div style='font-size:0.72rem; color:#8892b0; margin-top:0.2rem;'>EfficientNet-B3 · APTOS 2019</div>
    </div>
    <hr style='border-color:#1e3a5f; margin:0.8rem 0;'>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["🏠  Home", "🔬  Prediction", "🔥  Grad-CAM", "ℹ️  About"],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border-color:#1e3a5f; margin:0.8rem 0;'>", unsafe_allow_html=True)

    # Model status
    with st.spinner("Loading model…"):
        model, device, model_loaded = load_model(MODEL_PATH)

    status_color = "#2ecc71" if model_loaded else "#e67e22"
    status_text  = "Model loaded ✓" if model_loaded else "Demo mode (no weights)"
    st.markdown(f"""
    <div style='background:#0d1b2a; border:1px solid #1e3a5f; border-radius:10px;
                padding:0.7rem 1rem; font-size:0.8rem;'>
        <div style='color:#8892b0; margin-bottom:4px;'>⚙️ Model Status</div>
        <div style='color:{status_color}; font-weight:600;'>{status_text}</div>
        <div style='color:#8892b0; margin-top:4px;'>Device: <span style='color:#64b5f6;'>{str(device).upper()}</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <hr style='border-color:#1e3a5f; margin:0.8rem 0;'>
    <div class='disclaimer'>
        ⚠️ <strong>Medical Disclaimer</strong><br>
        This tool is for research purposes only and does not constitute medical advice.
        Always consult a qualified ophthalmologist for diagnosis.
    </div>
    """, unsafe_allow_html=True)

# ── Route pages ──────────────────────────────────────────────────────────────
page_key = page.split("  ")[1] if "  " in page else page

if page_key == "Home":
    from pages.home import render
    render()
elif page_key == "Prediction":
    from pages.prediction import render
    render(model, device)
elif page_key == "Grad-CAM":
    from pages.gradcam_page import render
    render(model, device)
elif page_key == "About":
    from pages.about_project import render
    render()
