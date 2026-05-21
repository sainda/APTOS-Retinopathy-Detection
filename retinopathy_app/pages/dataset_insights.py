"""Dataset Insights page — charts, metrics, confusion matrix, training curves."""
import streamlit as st
import os, json
from config import ASSETS, CLASS_NAMES


def _load_text(path):
    if os.path.exists(path):
        with open(path) as f:
            return f.read()
    return None


def _load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _img_card(path, title):
    if os.path.exists(path):
        st.markdown(f"<div class='card'><div style='color:#8892b0; font-size:0.78rem;"
                    f"margin-bottom:0.6rem;'>{title.upper()}</div>", unsafe_allow_html=True)
        st.image(path, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='info-box'>Image not found: {os.path.basename(path)}</div>",
                    unsafe_allow_html=True)


def render():
    st.markdown("<div class='hero' style='padding:1.5rem;'>"
                "<div class='hero-title' style='font-size:1.8rem;'>📊 Dataset Insights</div>"
                "<div class='hero-subtitle'>APTOS 2019 — training results, metrics & analysis</div>"
                "</div>", unsafe_allow_html=True)

    tab_dist, tab_train, tab_cm, tab_report, tab_samples = st.tabs([
        "📈 Distribution",
        "📉 Training Curves",
        "🔲 Confusion Matrix",
        "📋 Classification Report",
        "🖼️ Sample Images",
    ])

    # ── Distribution ──────────────────────────────────────────────────────────
    with tab_dist:
        col1, col2 = st.columns([1.3, 1])
        with col1:
            _img_card(ASSETS["class_distribution"], "Class Distribution")
        with col2:
            st.markdown("<div class='section-title'>Dataset Overview</div>", unsafe_allow_html=True)
            rows = [
                ("Dataset",    "APTOS 2019 Blindness Detection"),
                ("Total",      "3,662 training images"),
                ("Task",       "5-class ordinal classification"),
                ("Split",      "80% train / 20% validation"),
                ("Resolution", "Variable (resized to 300×300)"),
                ("Source",     "Kaggle Competition"),
            ]
            for k, v in rows:
                st.markdown(f"""
                <div style='display:flex; justify-content:space-between; padding:0.45rem 0;
                            border-bottom:1px solid #1e3a5f; font-size:0.87rem;'>
                    <span style='color:#8892b0;'>{k}</span>
                    <span style='color:#e6f1ff; font-weight:500;'>{v}</span>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>Class Labels</div>", unsafe_allow_html=True)
            from config import CLASS_COLORS
            for i, (cls, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
                st.markdown(f"""
                <div style='display:flex; align-items:center; gap:0.7rem; margin-bottom:0.4rem;'>
                    <div style='width:10px; height:10px; border-radius:50%; background:{color};'></div>
                    <span style='color:#ccd6f6; font-size:0.85rem;'>{i} — {cls}</span>
                </div>
                """, unsafe_allow_html=True)

    # ── Training Curves ───────────────────────────────────────────────────────
    with tab_train:
        col1, col2 = st.columns(2)
        with col1:
            _img_card(ASSETS["training_curves_stage1"], "Stage 1 — Frozen Backbone")
        with col2:
            _img_card(ASSETS["training_curves_stage2"], "Stage 2 — Full Fine-tuning")

        if os.path.exists(ASSETS["comparison_f1_qwk"]):
            st.markdown("<br>", unsafe_allow_html=True)
            _img_card(ASSETS["comparison_f1_qwk"], "F1 & QWK Comparison (Standard vs TTA)")

        # History JSON metrics
        history = _load_json(ASSETS["history_json"])
        if history:
            with st.expander("📄 Raw Training History (JSON)"):
                st.json(history)

        comparison = _load_json(ASSETS["comparison_json"])
        if comparison:
            st.markdown("<div class='section-title'>Final Metrics Comparison</div>",
                        unsafe_allow_html=True)
            cols = st.columns(len(comparison))
            for col, (k, v) in zip(cols, comparison.items()):
                col.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-value' style='font-size:1.5rem;'>
                        {f"{float(v):.4f}" if isinstance(v, (int,float)) else v}
                    </div>
                    <div class='metric-label'>{k.replace("_"," ")}</div>
                </div>
                """, unsafe_allow_html=True)

    # ── Confusion Matrix ──────────────────────────────────────────────────────
    with tab_cm:
        col1, col2 = st.columns(2)
        with col1:
            _img_card(ASSETS["confusion_matrix"], "Confusion Matrix (Raw Counts)")
        with col2:
            _img_card(ASSETS["confusion_matrix_normalized"], "Confusion Matrix (Normalized)")

        if os.path.exists(ASSETS["misclassified"]):
            st.markdown("<br>", unsafe_allow_html=True)
            _img_card(ASSETS["misclassified"], "Misclassified Examples")

    # ── Classification Report ─────────────────────────────────────────────────
    with tab_report:
        report     = _load_text(ASSETS["classification_report"])
        report_tta = _load_text(ASSETS["classification_report_tta"])

        if report:
            st.markdown("<div class='section-title'>Standard Inference</div>",
                        unsafe_allow_html=True)
            st.code(report, language="text")
        if report_tta:
            st.markdown("<div class='section-title'>With TTA (Test-Time Augmentation)</div>",
                        unsafe_allow_html=True)
            st.code(report_tta, language="text")
        if not report and not report_tta:
            st.markdown("<div class='info-box'>Classification report files not found.</div>",
                        unsafe_allow_html=True)

    # ── Sample Images ─────────────────────────────────────────────────────────
    with tab_samples:
        _img_card(ASSETS["sample_images"], "Sample Retinal Images per Class")
