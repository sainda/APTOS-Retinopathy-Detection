"""
Inference utilities — single image + optional TTA.
"""
import torch
import torch.nn.functional as F
import numpy as np
from utils.model_loader import CLASS_NAMES


def predict(model, device, tensor_chw: np.ndarray) -> dict:
    """
    Run inference on a preprocessed CHW float32 numpy array.
    Returns dict with class, confidence, and all probabilities.
    """
    x = torch.tensor(tensor_chw).unsqueeze(0).float().to(device)  # 1xCxHxW

    with torch.no_grad():
        logits = model(x)
        probs  = F.softmax(logits, dim=1).squeeze().cpu().numpy()

    pred_idx    = int(np.argmax(probs))
    pred_class  = CLASS_NAMES[pred_idx]
    confidence  = float(probs[pred_idx])

    return {
        "class_idx":   pred_idx,
        "class_name":  pred_class,
        "confidence":  confidence,
        "probabilities": {cls: float(p) for cls, p in zip(CLASS_NAMES, probs)},
    }
