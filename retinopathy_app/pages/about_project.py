"""About Project page."""
import streamlit as st
import os, json
from config import ASSETS


def render():
    st.markdown("<div class='hero' style='padding:1.5rem;'>"
                "<div class='hero-title' style='font-size:1.8rem;'>ℹ️ About This Project</div>"
                "<div class='hero-subtitle'>Methodology, architecture, and technical details</div>"
                "</div>", unsafe_allow_html=True)

    tab_method, tab_arch, tab_train, tab_tech = st.tabs([
        "🔬 Methodology",
        "🧠 Architecture",
        "⚙️ Training Strategy",
        "🛠️ Technologies",
    ])

    # ── Methodology ───────────────────────────────────────────────────────────
    with tab_method:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            <div class='card'>
                <div style='color:#64b5f6; font-weight:600; font-size:1rem; margin-bottom:0.8rem;'>
                    🎯 Problem Statement
                </div>
                <div style='color:#a8c7fa; font-size:0.88rem; line-height:1.7;'>
                    Diabetic Retinopathy (DR) is a leading cause of preventable blindness.
                    Manual grading of fundus images by ophthalmologists is time-consuming and
                    subject to inter-grader variability.<br><br>
                    This project develops an automated AI screening system that classifies
                    retinal fundus images into 5 DR severity levels using deep learning,
                    enabling scalable mass screening.
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class='card'>
                <div style='color:#64b5f6; font-weight:600; font-size:1rem; margin-bottom:0.8rem;'>
                    🔄 Preprocessing Pipeline
                </div>
                <div style='color:#a8c7fa; font-size:0.88rem; line-height:1.7;'>
                    <strong style='color:#e6f1ff;'>1. Black Border Cropping</strong><br>
                    Removes uninformative dark borders common in fundus photography.<br><br>
                    <strong style='color:#e6f1ff;'>2. Resize to 300×300</strong><br>
                    Standardizes input dimensions for EfficientNet-B3.<br><br>
                    <strong style='color:#e6f1ff;'>3. CLAHE Enhancement</strong><br>
                    Contrast Limited Adaptive Histogram Equalization applied to the
                    L channel in LAB colorspace — enhances retinal vessel visibility.<br><br>
                    <strong style='color:#e6f1ff;'>4. ImageNet Normalization</strong><br>
                    Mean [0.485, 0.456, 0.406] / Std [0.229, 0.224, 0.225]
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class='card'>
                <div style='color:#64b5f6; font-weight:600; font-size:1rem; margin-bottom:0.8rem;'>
                    📊 Ordinal Classification
                </div>
                <div style='color:#a8c7fa; font-size:0.88rem; line-height:1.7;'>
                    DR severity follows a natural ordinal order (0 → 4).
                    Standard cross-entropy ignores this ordering.<br><br>
                    This model uses an <strong style='color:#e6f1ff;'>ordinal loss function</strong>
                    that penalizes predictions proportionally to their distance from the true label,
                    improving Quadratic Weighted Kappa (QWK) — the competition metric.<br><br>
                    QWK measures agreement between predicted and true grades,
                    with quadratic penalty for larger disagreements.
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class='card'>
                <div style='color:#64b5f6; font-weight:600; font-size:1rem; margin-bottom:0.8rem;'>
                    🔍 Grad-CAM Explainability
                </div>
                <div style='color:#a8c7fa; font-size:0.88rem; line-height:1.7;'>
                    Gradient-weighted Class Activation Mapping (Grad-CAM) provides
                    visual explanations by highlighting image regions that most
                    influenced the model's prediction.<br><br>
                    Gradients of the target class score flow back to the last
                    convolutional layer. Spatial importance is computed by
                    global average pooling of these gradients, then multiplied
                    by the feature maps and ReLU-activated.
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Architecture ──────────────────────────────────────────────────────────
    with tab_arch:
        st.markdown("""
        <div class='card'>
            <div style='color:#64b5f6; font-weight:600; font-size:1rem; margin-bottom:1rem;'>
                🧠 EfficientNet-B3 Architecture
            </div>
            <div style='color:#a8c7fa; font-size:0.88rem; line-height:1.7;'>
                EfficientNet scales network depth, width, and resolution uniformly using a
                compound coefficient. B3 offers an excellent accuracy/efficiency tradeoff.<br><br>
                <strong style='color:#e6f1ff;'>Key specs:</strong><br>
                • Input: 300×300×3<br>
                • Backbone: EfficientNet-B3 (pretrained on ImageNet)<br>
                • Feature dimension: 1536<br>
                • Custom head: Dropout(0.3) → Linear(1536, 5)<br>
                • Output: 5-class logits → Softmax probabilities
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Config JSON
        if os.path.exists(ASSETS["config_json"]):
            with open(ASSETS["config_json"]) as f:
                config = json.load(f)
            st.markdown("<div class='section-title'>Training Config</div>", unsafe_allow_html=True)
            st.json(config)

    # ── Training Strategy ─────────────────────────────────────────────────────
    with tab_train:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            <div class='card'>
                <div style='color:#64b5f6; font-weight:600; margin-bottom:0.8rem;'>
                    Stage 1 — Frozen Backbone
                </div>
                <div style='color:#a8c7fa; font-size:0.87rem; line-height:1.7;'>
                    • Backbone weights frozen<br>
                    • Only classifier head trained<br>
                    • Higher learning rate (1e-3)<br>
                    • Allows fast convergence of head<br>
                    • Prevents destroying pretrained features
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class='card'>
                <div style='color:#64b5f6; font-weight:600; margin-bottom:0.8rem;'>
                    Stage 2 — Full Fine-tuning
                </div>
                <div style='color:#a8c7fa; font-size:0.87rem; line-height:1.7;'>
                    • All layers unfrozen<br>
                    • Lower learning rate (1e-4)<br>
                    • Cosine annealing scheduler<br>
                    • Adapts backbone to retinal domain<br>
                    • Best model saved by QWK score
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class='card'>
            <div style='color:#64b5f6; font-weight:600; margin-bottom:0.8rem;'>
                ⚡ Test-Time Augmentation (TTA)
            </div>
            <div style='color:#a8c7fa; font-size:0.87rem; line-height:1.7;'>
                At inference time, multiple augmented versions of the input image are created
                (horizontal flip, vertical flip, rotations). The model predicts on each version
                and the probabilities are averaged. TTA consistently improves QWK and F1 scores
                by reducing prediction variance.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Technologies ──────────────────────────────────────────────────────────
    with tab_tech:
        techs = [
            ("🐍 Python 3.10+",       "Core programming language"),
            ("🔥 PyTorch",            "Deep learning framework — model training & inference"),
            ("🖼️ EfficientNet-B3",    "CNN backbone via torchvision"),
            ("📷 OpenCV",             "Image preprocessing — CLAHE, resizing, border crop"),
            ("🌐 Streamlit",          "Web application framework"),
            ("📊 Matplotlib/Seaborn", "Visualization and charts"),
            ("🔢 NumPy",              "Numerical operations"),
            ("🖼️ Pillow (PIL)",       "Image I/O and manipulation"),
            ("🗺️ Grad-CAM",           "Explainability — gradient-based heatmaps"),
        ]
        cols = st.columns(3)
        for i, (name, desc) in enumerate(techs):
            with cols[i % 3]:
                st.markdown(f"""
                <div class='card' style='padding:1rem;'>
                    <div style='color:#e6f1ff; font-weight:600; font-size:0.9rem;'>{name}</div>
                    <div style='color:#8892b0; font-size:0.8rem; margin-top:0.3rem;'>{desc}</div>
                </div>
                """, unsafe_allow_html=True)
