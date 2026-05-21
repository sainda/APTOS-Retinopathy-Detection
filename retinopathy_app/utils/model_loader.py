"""
EfficientNet-B3 loader — supports ordinal / standard checkpoint formats.
"""
import os
import torch
import torch.nn as nn
from torchvision import models
import streamlit as st

CLASS_NAMES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
NUM_CLASSES  = len(CLASS_NAMES)


def build_model(num_classes: int = NUM_CLASSES) -> nn.Module:
    model = models.efficientnet_b3(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    """Load model. Returns (model, device, is_loaded_from_file)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = build_model()

    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        # Handle various checkpoint formats
        if isinstance(checkpoint, dict):
            for key in ("model_state_dict", "state_dict", "model"):
                if key in checkpoint:
                    checkpoint = checkpoint[key]
                    break
        model.load_state_dict(checkpoint, strict=False)
        loaded = True
    else:
        loaded = False  # demo mode — random weights

    model.to(device)
    model.eval()
    return model, device, loaded
