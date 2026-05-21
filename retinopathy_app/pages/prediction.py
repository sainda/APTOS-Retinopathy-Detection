"""Prediction page."""
import hashlib
import time
import streamlit as st
from PIL import Image
from config import CLASS_COLORS, CLASS_NAMES, IMAGE_SIZE, SEVERITY_INFO
from utils.prediction import predict
from utils.preprocessing import preprocess_image
from utils.visualization import prob_bar_chart


def _severity_card(result):
    cls = result["class_name"]
    info = SEVERITY_INFO[cls]
    conf = result["confidence"] * 100
    st.markdown(
        f"<div class='card' style='border-color:{info['color']}33;'>"
        f"<div style='display:flex;align-items:center;gap:1rem;margin-bottom:1rem;'>"
        f"<div style='font-size:2.5rem;'>{info['icon']}</div>"
        f"<div>"
        f"<div style='color:#8892b0;font-size:0.78rem;text-transform:uppercase;'>Prediction</div>"
        f"<div style='font-size:1.6rem;font-weight:700;color:{info['color']};'>{cls}</div>"
        f"<div style='color:#8892b0;font-size:0.85rem;'>{info['level']}</div>"
        f"</div>"
        f"<div style='margin-left:auto;text-align:right;'>"
        f"<div style='color:#8892b0;font-size:0.78rem;'>Confidence</div>"
        f"<div style='font-size:1.8rem;font-weight:700;color:{info['color']};'>{conf:.1f}%</div>"
        f"</div></div>"
        f"<div style='background:#0d1b2a;border-radius:8px;height:8px;overflow:hidden;margin-bottom:1rem;'>"
        f"<div style='width:{conf:.1f}%;height:100%;background:{info['color']};border-radius:8px;'></div>"
        f"</div>"
        f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:0.8rem;font-size:0.85rem;'>"
        f"<div><div style='color:#64b5f6;font-weight:600;margin-bottom:0.3rem;'>Description</div>"
        f"<div style='color:#a8c7fa;'>{info['description']}</div></div>"
        f"<div><div style='color:#64b5f6;font-weight:600;margin-bottom:0.3rem;'>Recommendation</div>"
        f"<div style='color:#a8c7fa;'>{info['recommendation']}</div></div>"
        f"</div></div>",
        unsafe_allow_html=True,
    )


def _prob_bars(probabilities):
    st.markdown("<div class='section-title'>Class Probabilities</div>", unsafe_allow_html=True)
    for cls, color in zip(CLASS_NAMES, CLASS_COLORS):
        prob = probabilities.get(cls, 0) * 100
        st.markdown(
            f"<div class='prob-bar-wrap'>"
            f"<div style='display:flex;justify-content:space-between;margin-bottom:3px;'>"
            f"<span style='color:#ccd6f6;font-size:0.83rem;'>{cls}</span>"
            f"<span style='color:{color};font-size:0.83rem;font-weight:600;'>{prob:.1f}%</span>"
            f"</div>"
            f"<div class='prob-bar-bg'>"
            f"<div class='prob-bar-fill' style='width:{prob:.1f}%;background:{color};'></div>"
            f"</div></div>",
            unsafe_allow_html=True,
        )


def render(model, device):
    st.markdown(
        "<div class='hero' style='padding:1.5rem;'>"
        "<div class='hero-title' style='font-size:1.8rem;'>Retinal Image Analysis</div>"
        "<div class='hero-subtitle'>Upload a fundus photograph for AI-powered DR screening</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Drop a retinal fundus image here",
        type=["jpg", "jpeg", "png"],
    )

    # No file uploaded — clear all state
    if uploaded is None:
        for k in ["img_hash", "pred_result", "pred_tensor", "pred_original", "pred_preprocessed"]:
            st.session_state.pop(k, None)
        st.markdown(
            "<div class='info-box' style='text-align:center;padding:2rem;'>"
            "Upload a retinal fundus image to begin analysis."
            "</div>",
            unsafe_allow_html=True,
        )
        return

    # Compute MD5 hash of raw bytes — unique per image content
    raw_bytes = uploaded.getvalue()
    current_hash = hashlib.md5(raw_bytes).hexdigest()

    # New image detected — wipe previous prediction
    if st.session_state.get("img_hash") != current_hash:
        st.session_state["img_hash"] = current_hash
        for k in ["pred_result", "pred_tensor", "pred_original", "pred_preprocessed"]:
            st.session_state.pop(k, None)

    # Preprocess
    with st.spinner("Preprocessing image..."):
        original, preprocessed, tensor = preprocess_image(
            Image.open(uploaded), target_size=IMAGE_SIZE
        )

    # Always store the current tensor so the button uses the right one
    st.session_state["pred_tensor"] = tensor
    st.session_state["pred_original"] = original
    st.session_state["pred_preprocessed"] = preprocessed

    # Image preview
    st.markdown("<div class='section-title'>Image Preview</div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            "<div class='card' style='text-align:center;'>"
            "<div style='color:#8892b0;font-size:0.78rem;margin-bottom:0.5rem;'>ORIGINAL</div>",
            unsafe_allow_html=True,
        )
        st.image(original, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with col2:
        st.markdown(
            "<div class='card' style='text-align:center;'>"
            "<div style='color:#8892b0;font-size:0.78rem;margin-bottom:0.5rem;'>PREPROCESSED (CLAHE)</div>",
            unsafe_allow_html=True,
        )
        st.image(preprocessed, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Run button — always reads tensor from session_state (matches current image)
    if st.button("Run Analysis", use_container_width=True):
        with st.spinner("Running inference..."):
            time.sleep(0.2)
            result = predict(model, device, st.session_state["pred_tensor"])
        st.success("Analysis complete!")
        st.session_state["pred_result"] = result

    # Show results only if prediction exists for this image
    if "pred_result" not in st.session_state:
        return

    result = st.session_state["pred_result"]

    st.markdown("<div class='section-title'>Diagnosis Result</div>", unsafe_allow_html=True)
    _severity_card(result)

    col_prob, col_chart = st.columns([1, 1.2])
    with col_prob:
        _prob_bars(result["probabilities"])
    with col_chart:
        st.image(prob_bar_chart(result["probabilities"]), use_container_width=True)

    # Downloadable report
    st.markdown("<div class='section-title'>Report</div>", unsafe_allow_html=True)
    lines = [
        "DIABETIC RETINOPATHY SCREENING REPORT",
        "=" * 45,
        f"Predicted Class : {result['class_name']}",
        f"Confidence      : {result['confidence']*100:.2f}%",
        "",
        "Class Probabilities:",
    ]
    for cls, prob in result["probabilities"].items():
        lines.append(f"  {cls:<20} {prob*100:.2f}%")
    lines += [
        "",
        f"Level          : {SEVERITY_INFO[result['class_name']]['level']}",
        f"Description    : {SEVERITY_INFO[result['class_name']]['description']}",
        f"Recommendation : {SEVERITY_INFO[result['class_name']]['recommendation']}",
        "",
        "DISCLAIMER: For research purposes only. Not medical advice.",
    ]
    st.download_button(
        "Download Report",
        data="\n".join(lines),
        file_name="dr_screening_report.txt",
        mime="text/plain",
        use_container_width=True,
    )
