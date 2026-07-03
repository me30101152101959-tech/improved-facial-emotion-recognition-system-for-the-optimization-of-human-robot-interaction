"""
gradcam.py
==========
Grad-CAM (Gradient-weighted Class Activation Mapping) utility.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep
Networks via Gradient-based Localization", ICCV 2017.

Grad-CAM math, step by step
----------------------------
Let A^k be the k-th feature map (channel) produced by the target convolutional
layer, with shape (H, W). Let y^c be the model's raw score (logit) for class c
BEFORE softmax.

1. Importance weight for channel k, w.r.t. class c (global-average-pooled
   gradient):

        alpha_k^c = (1 / Z) * sum_i sum_j ( d y^c / d A^k_ij )

   where Z = H * W (number of spatial locations). In code this is simply
   `gradients.mean(dim=(H, W))` per channel.

2. Weighted combination of the forward activation maps, followed by ReLU
   (we only care about features that have a POSITIVE influence on class c):

        L_Grad-CAM^c = ReLU( sum_k alpha_k^c * A^k )

3. Normalize the resulting (H, W) heatmap to [0, 1]:

        L_norm = (L - min(L)) / (max(L) - min(L) + eps)

4. Resize (scale) L_norm from the small feature-map resolution (e.g. 3x3 for
   our 48x48 input model) up to the original input resolution using bilinear
   interpolation, so it can be overlaid on the original face crop.

This module implements exactly these four steps.
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
import cv2


class GradCAM:
    """
    Computes Grad-CAM heatmaps for a FERAttentionNet-style model that
    exposes `model.activations` and `model.gradients` (populated by the
    forward/backward hooks defined in model.py).
    """

    def __init__(self, model: torch.nn.Module):
        self.model = model

    @torch.enable_grad()
    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
        output_size: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, int, torch.Tensor]:
        """
        Args:
            input_tensor: (1, 1, 48, 48) preprocessed face crop (single image,
                batch size 1). Must NOT be wrapped in torch.no_grad().
            class_idx: which class to explain. If None, uses the model's own
                top prediction (argmax of the logits).
            output_size: (H, W) to resize the final heatmap to. If None,
                defaults to the input tensor's spatial size.

        Returns:
            heatmap: np.ndarray of shape (H, W), float32, values in [0, 1].
                     This is L_norm from step 3/4 above, resized.
            class_idx: the class index that was explained (int).
            probs: (num_classes,) softmax probabilities from this forward pass,
                   handy for displaying alongside the heatmap.
        """
        self.model.eval()
        input_tensor = input_tensor.clone().requires_grad_(True)

        # ---- Forward pass (this fires the forward hook -> model.activations) ---- #
        logits = self.model(input_tensor)                  # (1, num_classes)
        probs = F.softmax(logits, dim=1).squeeze(0)         # (num_classes,)

        if class_idx is None:
            class_idx = int(torch.argmax(probs).item())

        # ---- Backward pass for the SPECIFIC class we want to explain ------------ #
        # We backpropagate the score of only `class_idx`, exactly as required
        # by the Grad-CAM formula (y^c, not the total loss).
        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward(retain_graph=False)                  # fires backward hook -> model.gradients

        activations = self.model.activations[0]              # (C, h, w) -- A^k
        gradients = self.model.gradients[0]                  # (C, h, w) -- dy^c/dA^k

        # ---- Step 1: alpha_k^c = global-average-pooled gradients ---------------- #
        alpha = gradients.mean(dim=(1, 2))                    # (C,)

        # ---- Step 2: weighted combination + ReLU --------------------------------- #
        weighted_sum = torch.zeros(activations.shape[1:], dtype=activations.dtype)
        for k in range(activations.shape[0]):
            weighted_sum += alpha[k] * activations[k]
        cam = F.relu(weighted_sum)                            # (h, w)

        cam = cam.cpu().numpy()

        # ---- Step 3: normalize to [0, 1] ------------------------------------------ #
        cam_min, cam_max = cam.min(), cam.max()
        eps = 1e-8
        cam_norm = (cam - cam_min) / (cam_max - cam_min + eps)

        # ---- Step 4: scale (resize) to the input resolution ------------------------ #
        if output_size is None:
            output_size = (input_tensor.shape[2], input_tensor.shape[3])  # (H, W)
        heatmap = cv2.resize(cam_norm.astype(np.float32), (output_size[1], output_size[0]))

        return heatmap, class_idx, probs.detach()

    @staticmethod
    def overlay_heatmap(
        face_bgr: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.45,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """
        Overlays a normalized [0,1] Grad-CAM heatmap onto a BGR face image.

        Args:
            face_bgr: (H, W, 3) uint8 BGR image (the cropped face, at whatever
                resolution you want to display -- does not need to be 48x48).
            heatmap: (H, W) float32 heatmap, values in [0, 1] (already resized
                to match face_bgr's H, W).
            alpha: blend factor -- 0 = only original face, 1 = only heatmap.
            colormap: OpenCV colormap (JET gives the classic blue->red look:
                blue = low importance, red = high importance).

        Returns:
            overlay: (H, W, 3) uint8 BGR image, the face with heatmap overlaid.
        """
        heatmap_uint8 = np.uint8(255 * np.clip(heatmap, 0, 1))
        heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)   # (H, W, 3) BGR

        if heatmap_color.shape[:2] != face_bgr.shape[:2]:
            heatmap_color = cv2.resize(heatmap_color, (face_bgr.shape[1], face_bgr.shape[0]))

        overlay = cv2.addWeighted(face_bgr, 1 - alpha, heatmap_color, alpha, 0)
        return overlay


# --------------------------------------------------------------------------- #
# Quick self-test
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    from model import FERAttentionNet

    model = FERAttentionNet(num_classes=7)
    gradcam = GradCAM(model)

    dummy_face = torch.randn(1, 1, 48, 48)
    heatmap, class_idx, probs = gradcam.generate(dummy_face)

    print("Heatmap shape:", heatmap.shape, "min/max:", heatmap.min(), heatmap.max())
    print("Predicted class idx:", class_idx, "->", FERAttentionNet.EMOTIONS[class_idx])
    print("Probabilities:", probs.numpy().round(3))

    # Test overlay on a synthetic 48x48 grayscale-turned-BGR face
    fake_face_bgr = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
    overlay = GradCAM.overlay_heatmap(fake_face_bgr, heatmap)
    print("Overlay shape:", overlay.shape, "dtype:", overlay.dtype)
    print("GradCAM self-test passed.")
