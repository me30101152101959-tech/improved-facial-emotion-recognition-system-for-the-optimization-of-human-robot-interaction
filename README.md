# Explainable Facial Emotion Recognition for Human-Robot Interaction

A production-ready FER system that extends the CNN architecture from:

> Raj, R. & Demirkol, I. "An improved facial emotion recognition system using
> convolutional neural network for the optimization of human robot
> interaction." *Scientific Reports* 15, 38940 (2025).
> https://doi.org/10.1038/s41598-025-22835-0

The baseline paper uses a 4-block CNN (64→128→256→512 filters) trained on
FER2013 / RAF-DB / CK+, reporting 64% / 83% / 95% test accuracy respectively.
This project adds two things the original paper does **not** have:

1. **Spatial Attention** — a CBAM-style attention layer inserted right
   before the classifier head, which learns to weight the important facial
   regions (eyes, eyebrows, mouth) more heavily than background/skin before
   making a decision. This is expected to improve robustness to lighting,
   partial occlusion (e.g. masks), and background clutter compared to the
   baseline's plain CNN.
2. **Grad-CAM explainability** — every prediction can be visually explained
   with a heatmap showing exactly which pixels drove the decision, deployed
   live in a Streamlit web app with real-time webcam support. This turns the
   research paper's offline, static-image evaluation into an interactive,
   explainable, real-time HRI-ready product.

## Project structure

```
fer_project/
├── model.py          # FERAttentionNet: CNN + SpatialAttention + Grad-CAM hooks
├── gradcam.py         # GradCAM class: exact math to compute/normalize/scale heatmaps
├── train.py           # Training script for FER2013 (ImageFolder format)
├── app.py              # Streamlit real-time web app (webcam + Grad-CAM overlay)
├── requirements.txt
└── checkpoints/        # Trained weights land here (fer_attention_best.pt)
```

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get the data

Download FER2013 in "ImageFolder" layout (train/<class>/*.jpg,
test/<class>/*.jpg) — the Kaggle version linked in the paper works directly:
https://www.kaggle.com/datasets/msambare/fer2013

```
data/
├── train/
│   ├── angry/ ...
│   ├── disgust/ ...
│   ├── fear/ ...
│   ├── happy/ ...
│   ├── sad/ ...
│   ├── surprise/ ...
│   └── neutral/ ...
└── test/
    └── (same structure)
```

## 3. Train

```bash
python train.py --data_dir ./data --epochs 60 --batch_size 64 --lr 1e-3
```

This saves `checkpoints/fer_attention_best.pt` (best validation accuracy)
and `checkpoints/fer_attention_last.pt` (final epoch), matching the format
`app.py` expects to load.

Quick sanity checks (no data/training needed) are built into each module:

```bash
python model.py     # verifies architecture shapes + Grad-CAM hooks fire correctly
python gradcam.py    # verifies the Grad-CAM math produces a valid [0,1] heatmap
```

## 4. Run the web app

```bash
streamlit run app.py
```

The app has two capture modes, selectable in the sidebar:

- **Live Webcam (real-time, streamlit-webrtc)** — continuous video with
  live Grad-CAM overlay and a constantly updating probability bar chart.
  This is the recommended, genuinely real-time mode.
- **Snapshot (st.camera_input)** — takes a single photo per click and runs
  the same pipeline on it. No extra dependencies beyond core Streamlit;
  useful as a fallback if WebRTC isn't available in your deployment
  environment.

If no checkpoint is found at `checkpoints/fer_attention_best.pt`, the app
still launches (with a visible warning) using random weights, so you can
verify the UI/pipeline before training finishes.

## Notes on the two new modules

- **`SpatialAttention` (in `model.py`)**: takes the last conv block's
  feature maps, channel-pools them (max + average), passes the result
  through a 7×7 conv + sigmoid to get a single-channel spatial weighting
  map in `[0,1]`, and multiplies it back onto the feature maps. This is the
  standard CBAM spatial-attention submodule, adapted here for 48×48
  grayscale FER input.
- **`GradCAM` (in `gradcam.py`)**: implements the four Grad-CAM steps
  explicitly — (1) global-average-pool the class-specific gradients into
  per-channel importance weights `alpha_k^c`, (2) compute a weighted sum of
  the forward activation maps followed by ReLU, (3) min-max normalize to
  `[0, 1]`, (4) bilinear-resize up to the display resolution. See the
  module docstring for the exact formulas.

## Honest scope note

Spatial Attention and Grad-CAM are both well-established techniques in the
broader deep learning literature (not new inventions). What *is* new here,
relative to the referenced paper, is applying both together as an
architectural upgrade to this specific FER-for-HRI CNN, and shipping it as
an interactive, explainable, real-time web application rather than a static
offline evaluation — which is a meaningful, demonstrable engineering
contribution for a graduation project or portfolio piece, even though the
underlying techniques themselves are not novel research contributions to
the field of AI at large.
