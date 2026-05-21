"""
Visualization helpers for probability charts and report generation.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import io
from PIL import Image

CLASS_NAMES  = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
CLASS_COLORS = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c", "#8e1a1a"]


def prob_bar_chart(probabilities: dict) -> Image.Image:
    """Horizontal bar chart of class probabilities."""
    classes = list(probabilities.keys())
    values  = [probabilities[c] * 100 for c in classes]
    colors  = CLASS_COLORS

    fig, ax = plt.subplots(figsize=(7, 3.2))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")

    bars = ax.barh(classes, values, color=colors, height=0.55, edgecolor="none")

    for bar, val in zip(bars, values):
        ax.text(
            min(val + 1.5, 97), bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", ha="left",
            color="white", fontsize=10, fontweight="bold"
        )

    ax.set_xlim(0, 105)
    ax.set_xlabel("Probability (%)", color="#aaaaaa", fontsize=9)
    ax.tick_params(colors="white", labelsize=10)
    ax.spines[:].set_visible(False)
    ax.xaxis.set_visible(False)
    plt.tight_layout(pad=0.5)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


def fig_to_pil(fig) -> Image.Image:
    """Convert matplotlib figure to PIL Image."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)
