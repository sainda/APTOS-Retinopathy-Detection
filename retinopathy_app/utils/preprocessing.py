"""
Preprocessing pipeline - identical to training pipeline.
"""
import cv2
import numpy as np
from PIL import Image


def crop_black_borders(img: np.ndarray, tolerance: int = 7) -> np.ndarray:
    """Crop black borders from retinal fundus images."""
    if img.ndim == 2:
        mask = img > tolerance
    else:
        mask = img.max(axis=2) > tolerance
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        return img
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return img[rmin:rmax + 1, cmin:cmax + 1]


def apply_clahe(img: np.ndarray) -> np.ndarray:
    """CLAHE on L channel of LAB colorspace."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess_image(pil_image: Image.Image, target_size: int = 300) -> tuple:
    """
    Full preprocessing pipeline.
    Returns: (original_np, preprocessed_np, tensor_chw_float32)
    """
    img = np.array(pil_image.convert("RGB"))
    original = img.copy()

    img = crop_black_borders(img)
    img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)
    img = apply_clahe(img)
    preprocessed = img.copy()

    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = img.astype(np.float32) / 255.0
    tensor = (tensor - mean) / std
    tensor = tensor.transpose(2, 0, 1)  # HWC -> CHW

    return original, preprocessed, tensor
