"""
Central configuration — update MODEL_PATH to point to your V7 folder.
"""
import os

# ── Path to your trained model ──────────────────────────────────────────────
V7_DIR     = r"C:\Users\21628\OneDrive\Bureau\DeepProject\projet DL\V7"
MODEL_PATH = os.path.join(V7_DIR, "final_model_aptos_ordinal_effnetb3.pth")

# ── Asset paths (charts generated during training) ──────────────────────────
ASSETS = {
    "confusion_matrix":            os.path.join(V7_DIR, "confusion_matrix.png"),
    "confusion_matrix_normalized": os.path.join(V7_DIR, "confusion_matrix_normalized.png"),
    "training_curves_stage1":      os.path.join(V7_DIR, "training_curves_stage1.png"),
    "training_curves_stage2":      os.path.join(V7_DIR, "training_curves_stage2.png"),
    "class_distribution":          os.path.join(V7_DIR, "class_distribution.png"),
    "gradcam_examples":            os.path.join(V7_DIR, "gradcam_examples.png"),
    "sample_images":               os.path.join(V7_DIR, "sample_images.png"),
    "misclassified":               os.path.join(V7_DIR, "misclassified_images.png"),
    "comparison_f1_qwk":           os.path.join(V7_DIR, "comparison_f1_qwk.png"),
    "classification_report":       os.path.join(V7_DIR, "classification_report.txt"),
    "classification_report_tta":   os.path.join(V7_DIR, "classification_report_tta.txt"),
    "history_json":                os.path.join(V7_DIR, "history.json"),
    "comparison_json":             os.path.join(V7_DIR, "comparison.json"),
    "config_json":                 os.path.join(V7_DIR, "config.json"),
}

# ── Model / preprocessing ────────────────────────────────────────────────────
IMAGE_SIZE   = 300
CLASS_NAMES  = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
CLASS_COLORS = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c", "#8e1a1a"]

# ── Severity info shown after prediction ────────────────────────────────────
SEVERITY_INFO = {
    "No_DR": {
        "icon": "✅",
        "level": "Normal",
        "color": "#2ecc71",
        "css_class": "severity-no_dr",
        "description": "No visible signs of diabetic retinopathy detected.",
        "symptoms": "No symptoms related to DR.",
        "recommendation": "Continue regular annual eye exams. Maintain good blood sugar control.",
    },
    "Mild": {
        "icon": "🟡",
        "level": "Mild DR",
        "color": "#f1c40f",
        "css_class": "severity-mild",
        "description": "Microaneurysms present — earliest clinical sign of diabetic retinopathy.",
        "symptoms": "Usually asymptomatic at this stage.",
        "recommendation": "Schedule follow-up in 9–12 months. Optimize glycemic and blood pressure control.",
    },
    "Moderate": {
        "icon": "🟠",
        "level": "Moderate DR",
        "color": "#e67e22",
        "css_class": "severity-moderate",
        "description": "More than microaneurysms but less than severe NPDR. Dot/blot hemorrhages and hard exudates may be present.",
        "symptoms": "Possible mild blurring of vision.",
        "recommendation": "Ophthalmology referral within 6 months. Strict metabolic control required.",
    },
    "Severe": {
        "icon": "🔴",
        "level": "Severe DR",
        "color": "#e74c3c",
        "css_class": "severity-severe",
        "description": "Severe non-proliferative DR. Extensive hemorrhages in all 4 quadrants, venous beading, or IRMA.",
        "symptoms": "Noticeable vision changes, floaters.",
        "recommendation": "Urgent ophthalmology referral within 1 month. High risk of progression to PDR.",
    },
    "Proliferate_DR": {
        "icon": "🚨",
        "level": "Proliferative DR",
        "color": "#8e1a1a",
        "css_class": "severity-proliferate",
        "description": "Most advanced stage. Neovascularization on disc or elsewhere, vitreous hemorrhage, or tractional retinal detachment.",
        "symptoms": "Significant vision loss, dark spots, sudden vision changes.",
        "recommendation": "Immediate ophthalmology referral. Laser photocoagulation or anti-VEGF treatment may be required.",
    },
}
