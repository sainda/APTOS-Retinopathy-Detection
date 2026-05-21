"""
Grad-CAM implementation for EfficientNet-B3.
Hooks into the last convolutional block.
"""
import torch
import torch.nn.functional as F
import numpy as np
import cv2


class GradCAM:
    def __init__(self, model, target_layer):
        self.model        = model
        self.target_layer = target_layer
        self.gradients    = None
        self.activations  = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, tensor_chw: np.ndarray, class_idx: int = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.
        Returns heatmap as float32 array in [0,1], same spatial size as input.
        """
        self.model.eval()
        x = torch.tensor(tensor_chw).unsqueeze(0).float()
        x = x.to(next(self.model.parameters()).device)
        x.requires_grad_()

        logits = self.model(x)

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        self.model.zero_grad()
        logits[0, class_idx].backward()

        # Pool gradients over spatial dims
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam     = (weights * self.activations).sum(dim=1).squeeze()  # (H, W)
        cam     = F.relu(cam)

        # Normalize
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        # Resize to input size
        h = tensor_chw.shape[1]
        w = tensor_chw.shape[2]
        cam = cv2.resize(cam, (w, h))
        return cam.astype(np.float32)


def get_gradcam_target_layer(model):
    """Return the last conv block of EfficientNet-B3."""
    return model.features[-1]


def overlay_heatmap(original_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlay Grad-CAM heatmap on original image."""
    h, w = original_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))

    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colormap      = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colormap_rgb  = cv2.cvtColor(colormap, cv2.COLOR_BGR2RGB)

    overlay = (alpha * colormap_rgb + (1 - alpha) * original_rgb).astype(np.uint8)
    return overlay, colormap_rgb
