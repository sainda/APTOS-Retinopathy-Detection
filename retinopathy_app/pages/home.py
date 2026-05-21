"""Home / landing page."""
import streamlit as st
import json, os
from config import ASSETS, CLASS_NAMES, CLASS_COLORS


def _load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def render():
    # ── Hero ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class='hero'>
        <div style='font-size:3rem; margin-bottom:0.5rem;'>👁️</div>
        <div class='hero-title'>Diabetic Retinopathy Detection</div>
        <div class='hero-subtitle'>
            AI-powered clinical screening assistant using deep learning on retinal fundus images
        </div>
        <div>
            <span class='hero-badge'>EfficientNet-B3</span>
            <span class='hero-badge'>APTOS 2019</span>
            <span class='hero-badge'>Ordinal Classification</span>
            <span class='hero-badge'>Grad-CAM XAI</span>
            <span class='hero-badge'>TTA</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Metrics ───────────────────────────────────────────────────────────────
    comparison = _load_json(ASSETS["comparison_json"])
    history    = _load_json(ASSETS["history_json"])

    # Try to extract best metrics from comparison.json
    acc  = comparison.get("accuracy_tta",  comparison.get("accuracy",  "—"))
    f1   = comparison.get("macro_f1_tta",  comparison.get("macro_f1",  "—"))
    qwk  = comparison.get("qwk_tta",       comparison.get("qwk",       "—"))

    def fmt(v):
        try:    return f"{float(v):.4f}"
        except: return str(v)

    c1, c2, c3, c4 = st.columns(4)
    for col, label, value, icon in [
        (c1, "Accuracy",  fmt(acc),  "🎯"),
        (c2, "Macro F1",  fmt(f1),   "📊"),
        (c3, "QWK Score", fmt(qwk),  "⭐"),
        (c4, "Classes",   "5",       "🏷️"),
    ]:
        col.markdown(f"""
        <div class='metric-card'>
            <div style='font-size:1.6rem;'>{icon}</div>
            <div class='metric-value'>{value}</div>
            <div class='metric-label'>{label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── What is DR ────────────────────────────────────────────────────────────
    col_a, col_b = st.columns([1.1, 1])

    with col_a:
        st.markdown("<div class='section-title'>What is Diabetic Retinopathy?</div>", unsafe_allow_html=True)
        st.markdown("""
        <div class='card'>
            <p style='color:#a8c7fa; line-height:1.75; font-size:0.92rem;'>
            <strong style='color:#e6f1ff;'>Diabetic Retinopathy (DR)</strong> is a diabetes complication
            that affects the eyes. It's caused by damage to the blood vessels of the light-sensitive
            tissue at the back of the eye (retina).<br><br>
            DR is the <strong style='color:#64b5f6;'>leading cause of blindness</strong> in working-age adults worldwide.
            Early detection through retinal screening is critical — most vision loss from DR is preventable
            with timely treatment.<br><br>
            This AI system analyzes <strong style='color:#64b5f6;'>fundus photographs</strong> and classifies
            them into 5 severity levels, enabling automated mass screening.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown("<div class='section-title'>Severity Scale</div>", unsafe_allow_html=True)
        colors = CLASS_COLORS
        descs  = [
            "No visible signs of DR",
            "Microaneurysms only",
            "More than microaneurysms",
            "Severe NPDR — high risk",
            "Neovascularization present",
        ]
        for cls, color, desc in zip(CLASS_NAMES, colors, descs):
            st.markdown(f"""
            <div style='display:flex; align-items:center; gap:0.8rem; margin-bottom:0.55rem;
                        background:#112240; border:1px solid #1e3a5f; border-radius:10px;
                        padding:0.55rem 0.9rem;'>
                <div style='width:12px; height:12px; border-radius:50%;
                            background:{color}; flex-shrink:0;'></div>
                <div>
                    <span style='color:#e6f1ff; font-weight:600; font-size:0.88rem;'>{cls}</span>
                    <span style='color:#8892b0; font-size:0.8rem; margin-left:0.5rem;'>{desc}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Project info cards ────────────────────────────────────────────────────
    st.markdown("<div class='section-title'>Project Overview</div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class='card'>
            <div style='font-size:1.5rem; margin-bottom:0.5rem;'>🗃️</div>
            <div style='color:#64b5f6; font-weight:600; margin-bottom:0.4rem;'>Dataset</div>
            <div style='color:#a8c7fa; font-size:0.85rem; line-height:1.6;'>
                APTOS 2019 Blindness Detection<br>
                3,662 training images<br>
                High-resolution fundus photos<br>
                5-class ordinal labels
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class='card'>
            <div style='font-size:1.5rem; margin-bottom:0.5rem;'>🧠</div>
            <div style='color:#64b5f6; font-weight:600; margin-bottom:0.4rem;'>Model</div>
            <div style='color:#a8c7fa; font-size:0.85rem; line-height:1.6;'>
                EfficientNet-B3 backbone<br>
                Transfer learning (ImageNet)<br>
                2-stage fine-tuning<br>
                Ordinal loss function
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class='card'>
            <div style='font-size:1.5rem; margin-bottom:0.5rem;'>⚙️</div>
            <div style='color:#64b5f6; font-weight:600; margin-bottom:0.4rem;'>Pipeline</div>
            <div style='color:#a8c7fa; font-size:0.85rem; line-height:1.6;'>
                Black border cropping<br>
                CLAHE enhancement<br>
                Test-Time Augmentation<br>
                Grad-CAM explainability
            </div>
        </div>
        """, unsafe_allow_html=True)
