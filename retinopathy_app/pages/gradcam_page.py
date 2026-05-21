"""Grad-CAM explainability page."""
import streamlit as st
import numpy as np
from PIL import Image
import os

from config import ASSETS, CLASS_NAMES, IMAGE_SIZE
from utils.preprocessing import preprocess_image
from utils.gradcam import GradCAM, get_gradcam_target_layer, overlay_heatmap
from utils.prediction import predict


def render(model, device):
    st.markdown("<div class='hero' style='padding:1.5rem;'>"
                "<div class='hero-title' style='font-size:1.8rem;'>🔥 Grad-CAM Explainability</div>"
                "<div class='hero-subtitle'>"
                "Visual explanation of model decisions via Gradient-weighted Class Activation Mapping"
                "</div></div>", unsafe_allow_html=True)

    st.markdown("""
    <div class='info-box'>
        <strong>How it works:</strong> Grad-CAM computes the gradient of the predicted class score
        with respect to the last convolutional feature maps. Regions with high gradient magnitude
        (shown in <span style='color:#ff4444;'>red/yellow</span>) are the areas that most influenced
        the model's prediction.
    </div>
    <br>
    """, unsafe_allow_html=True)

    # ── Option 1: use image from prediction session ───────────────────────────
    use_session = (
        "last_tensor" in st.session_state
        and "last_original" in st.session_state
    )

    tab1, tab2 = st.tabs(["📤  Upload New Image", "♻️  Use Last Prediction"])

    tensor   = None
    original = None
    result   = None

    with tab1:
        uploaded = st.file_uploader(
            "Upload retinal image for Grad-CAM",
            type=["jpg", "jpeg", "png"],
            key="gradcam_upload",
        )
        if uploaded:
            pil_img = Image.open(uploaded)
            with st.spinner("Preprocessing…"):
                original, _, tensor = preprocess_image(pil_img, target_size=IMAGE_SIZE)
            result = predict(model, device, tensor)

    with tab2:
        if use_session:
            st.markdown("<div class='info-box'>Using image from the Prediction page.</div>",
                        unsafe_allow_html=True)
            if st.button("Generate Grad-CAM for last prediction", key="gradcam_session"):
                tensor   = st.session_state["last_tensor"]
                original = st.session_state["last_original"]
                result   = st.session_state["last_result"]
        else:
            st.markdown("<div class='info-box'>No prediction found. Run a prediction first or upload an image above.</div>",
                        unsafe_allow_html=True)

    if tensor is None or original is None:
        # Show training examples from V7
        if os.path.exists(ASSETS["gradcam_examples"]):
            st.markdown("<div class='section-title'>Training Grad-CAM Examples</div>",
                        unsafe_allow_html=True)
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.image(ASSETS["gradcam_examples"], use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        return

    # ── Generate Grad-CAM ─────────────────────────────────────────────────────
    with st.spinner("Generating Grad-CAM heatmap…"):
        target_layer = get_gradcam_target_layer(model)
        gradcam      = GradCAM(model, target_layer)
        heatmap      = gradcam.generate(tensor, class_idx=result["class_idx"] if result else None)
        overlay, colormap = overlay_heatmap(original, heatmap)

    # ── Display ───────────────────────────────────────────────────────────────
    if result:
        cls   = result["class_name"]
        conf  = result["confidence"] * 100
        from config import SEVERITY_INFO, CLASS_COLORS, CLASS_NAMES
        color = CLASS_COLORS[CLASS_NAMES.index(cls)]
        st.markdown(f"""
        <div style='background:#112240; border:1px solid {color}44; border-radius:12px;
                    padding:0.8rem 1.2rem; margin-bottom:1rem; display:flex; gap:1.5rem;
                    align-items:center;'>
            <div>
                <span style='color:#8892b0; font-size:0.78rem;'>PREDICTION</span><br>
                <span style='color:{color}; font-weight:700; font-size:1.1rem;'>{cls}</span>
            </div>
            <div>
                <span style='color:#8892b0; font-size:0.78rem;'>CONFIDENCE</span><br>
                <span style='color:{color}; font-weight:700; font-size:1.1rem;'>{conf:.1f}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='section-title'>Visualization</div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    for col, img, label in [
        (c1, original,  "Original Image"),
        (c2, colormap,  "Grad-CAM Heatmap"),
        (c3, overlay,   "Overlay"),
    ]:
        with col:
            st.markdown(f"<div class='card' style='text-align:center;'>"
                        f"<div style='color:#8892b0; font-size:0.78rem; margin-bottom:0.5rem;'>"
                        f"{label.upper()}</div>", unsafe_allow_html=True)
            st.image(img, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class='info-box' style='margin-top:1rem;'>
        🔴 <strong>Red/Yellow regions</strong> — areas that most influenced the model's prediction.<br>
        🔵 <strong>Blue/Green regions</strong> — areas with low influence on the decision.<br>
        The heatmap is overlaid on the original image to show spatial correspondence with retinal structures.
    </div>
    """, unsafe_allow_html=True)

    # ── Training examples ─────────────────────────────────────────────────────
    if os.path.exists(ASSETS["gradcam_examples"]):
        with st.expander("📸 View Training Grad-CAM Examples"):
            st.image(ASSETS["gradcam_examples"], use_container_width=True)
