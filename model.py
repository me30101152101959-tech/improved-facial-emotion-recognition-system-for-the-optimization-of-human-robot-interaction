"""
model.py
========
Production-ready Facial Emotion Recognition (FER) model for Human-Robot
Interaction (HRI), built on top of the CNN architecture described in:

    Raj, R. & Demirkol, I. "An improved facial emotion recognition system
    using convolutional neural network for the optimization of human robot
    interaction." Scientific Reports 15, 38940 (2025).

The baseline paper uses a 4-block CNN (2 conv layers per block, BatchNorm,
ReLU, MaxPool, Dropout; filters growing 64 -> 128 -> 256 -> 512) followed by
a dense classifier. This module extends that baseline with two additions
that the original paper does NOT have:

    1. A CBAM-style Spatial Attention module inserted right before the
       classifier head, which forces the network to weight the spatially
       important facial regions (eyes, eyebrows, mouth) more heavily than
       background / skin regions before making a decision.
    2. Forward/backward hooks on the last convolutional block so that
       Grad-CAM heatmaps can be produced for any prediction, making the
       model explainable rather than a black box -- important for trust
       in an HRI setting.

Author: (your name here)
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 1. Spatial Attention Module (CBAM-style)
# --------------------------------------------------------------------------- #
class SpatialAttention(nn.Module):
    """
    Spatial Attention layer.

    Given a feature map of shape (B, C, H, W), this layer produces a single
    1-channel attention map of shape (B, 1, H, W) with values in [0, 1] and
    multiplies it back onto the input feature map. Spatial locations that
    are important for the task (e.g. eyes, eyebrows, mouth for emotion)
    get a value close to 1; unimportant locations (background, cheeks,
    forehead) get a value close to 0.

    How it works (no heavy math, just the mechanics):
      1. Squeeze the channel dimension in two ways: max over channels and
         mean over channels. Each produces a (B, 1, H, W) map.
      2. Concatenate them -> (B, 2, H, W). This is a compact per-pixel
         summary of "how activated is this location, in general".
      3. Pass through a single 7x7 conv -> (B, 1, H, W) raw attention score.
      4. Sigmoid to squash into [0, 1].
      5. Multiply element-wise (with broadcasting) back onto the original
         feature map. Channels are untouched; only the SPATIAL weighting
         changes -- hence "spatial" attention.
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd to preserve spatial size"
        padding = kernel_size // 2
        # in_channels=2 because we concat [max_pool, avg_pool] along channel dim
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)   # (B, 1, H, W)
        avg_pool = torch.mean(x, dim=1, keepdim=True)      # (B, 1, H, W)
        pooled = torch.cat([max_pool, avg_pool], dim=1)    # (B, 2, H, W)

        attention_map = self.sigmoid(self.conv(pooled))    # (B, 1, H, W), values in [0,1]

        # Broadcast-multiply: every channel of x gets scaled by the SAME
        # spatial attention map, so spatial importance is shared across
        # channels while channel content (WHAT is detected) is untouched.
        out = x * attention_map
        return out, attention_map


# --------------------------------------------------------------------------- #
# 2. Convolutional block helper (matches the paper's "2 conv + BN + ReLU +
#    MaxPool + Dropout" building block, repeated 4 times with filters
#    64 -> 128 -> 256 -> 512)
# --------------------------------------------------------------------------- #
class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block(x)
        x = self.pool(x)
        x = self.drop(x)
        return x


# --------------------------------------------------------------------------- #
# 3. Full FER model: 4 ConvBlocks -> SpatialAttention -> Classifier
# --------------------------------------------------------------------------- #
class FERAttentionNet(nn.Module):
    """
    CNN + Spatial Attention for 48x48 grayscale facial emotion recognition.

    Input:  (B, 1, 48, 48)  -- grayscale, matches FER2013 format
    Output: (B, num_classes) raw logits (apply softmax externally for
            probabilities, or use nn.CrossEntropyLoss which does it for you)

    Grad-CAM support:
        This model registers a forward hook and a backward hook on
        `self.block4` (the LAST convolutional block, i.e. the last set of
        feature maps before spatial attention/pooling). These hooks save:
            - self.activations : the feature maps A^k produced by block4
            - self.gradients    : the gradients dy^c/dA^k flowing back into
                                   block4 during backward()
        Both are required to compute a Grad-CAM heatmap (see gradcam.py).
    """

    EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

    def __init__(self, num_classes: int = 7, in_channels: int = 1, dropout: float = 0.25):
        super().__init__()

        # ---- Feature extractor: 4 conv blocks, filters 64 -> 512 --------- #
        self.block1 = ConvBlock(in_channels, 64, dropout)   # 48x48 -> 24x24
        self.block2 = ConvBlock(64, 128, dropout)            # 24x24 -> 12x12
        self.block3 = ConvBlock(128, 256, dropout)           # 12x12 -> 6x6
        self.block4 = ConvBlock(256, 512, dropout)           # 6x6   -> 3x3  <- Grad-CAM target layer

        # ---- Novel addition #1: Spatial Attention ------------------------ #
        self.spatial_attention = SpatialAttention(kernel_size=7)

        # ---- Classifier head ---------------------------------------------- #
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))     # (B, 512, 3, 3) -> (B, 512, 1, 1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),   # raw logits, softmax applied externally
        )

        # ---- Novel addition #2: Grad-CAM hook storage --------------------- #
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._register_gradcam_hooks()

        self._init_weights()

    # ------------------------------------------------------------------ #
    # Hook registration for Grad-CAM
    # ------------------------------------------------------------------ #
    def _register_gradcam_hooks(self):
        """
        Registers a forward hook to capture the activations A^k of the last
        conv block, and a full backward hook to capture the gradients
        dy^c/dA^k flowing into that same layer. Both tensors are required
        by the Grad-CAM formula (see gradcam.py for the exact math).
        """

        def forward_hook(module, inp, output):
            # output: (B, 512, 3, 3) feature maps from block4
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            # grad_output[0]: dLoss/d(output of block4), same shape as activations
            self.gradients = grad_output[0].detach()

        # Forward hook: saves feature maps every forward() call
        self.block4.register_forward_hook(forward_hook)
        # Full backward hook: saves gradients every backward() call
        self.block4.register_full_backward_hook(backward_hook)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    # ------------------------------------------------------------------ #
    # Forward pass
    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """
        Args:
            x: (B, 1, 48, 48) input batch of grayscale face crops.
            return_attention: if True, also returns the spatial attention
                map (useful for visualization / debugging, separate from
                Grad-CAM).

        Returns:
            logits: (B, num_classes)
            attention_map (optional): (B, 1, 3, 3) if return_attention=True
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)                        # <- Grad-CAM hooks fire here

        x, attention_map = self.spatial_attention(x)

        x = self.global_pool(x)
        logits = self.classifier(x)

        if return_attention:
            return logits, attention_map
        return logits


# --------------------------------------------------------------------------- #
# Quick self-test: run `python model.py` to sanity-check shapes and that the
# Grad-CAM hooks actually populate activations/gradients after a backward pass.
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    model = FERAttentionNet(num_classes=7)
    model.train()

    dummy_input = torch.randn(4, 1, 48, 48, requires_grad=True)
    logits = model(dummy_input)
    print("Logits shape:", logits.shape)  # expected: (4, 7)

    # Simulate a training step to confirm Grad-CAM hooks populate correctly
    target_class = torch.tensor([3, 0, 5, 1])  # arbitrary target classes
    loss = F.cross_entropy(logits, target_class)
    loss.backward()

    print("Activations captured:", model.activations.shape)  # (4, 512, 3, 3)
    print("Gradients captured:  ", model.gradients.shape)    # (4, 512, 3, 3)
    print("Model self-test passed.")
