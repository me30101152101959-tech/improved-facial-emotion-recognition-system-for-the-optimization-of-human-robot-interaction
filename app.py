"""
app.py
======
Real-time Facial Emotion Recognition web app for Human-Robot Interaction.

Pipeline (per frame):
    1. Capture a frame from the webcam.
    2. Detect the face using OpenCV's Haar Cascade classifier.
    3. Crop + preprocess the face (grayscale, 48x48, normalized) to match
       training.
    4. Run the FERAttentionNet model -> emotion probabilities.
    5. Run Grad-CAM on the predicted class -> a heatmap highlighting which
       facial regions (eyes, eyebrows, mouth, etc.) drove the decision.
    6. Overlay the heatmap on the face and draw the bounding box + label on
       the video frame.
    7. Display live classification probabilities in a bar chart.

Two capture modes are provided (both requested in the original spec):

    A) "Live Webcam (streamlit-webrtc)" -- genuinely real-time, continuous
       video streaming with per-frame Grad-CAM overlay. This is the
       recommended mode and requires `pip install streamlit-webrtc av`.

    B) "Snapshot (st.camera_input)" -- simpler fallback that needs no extra
       dependencies. Captures a single photo per click and runs the same
       pipeline on it. Useful for quick testing or environments where
       streamlit-webrtc/WebRTC is unavailable (e.g. some sandboxed
       deployments).

Run with:
    streamlit run app.py
"""

from __future__ import annotations
import threading
import time
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
import torch

from model import FERAttentionNet
from gradcam import GradCAM

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
CHECKPOINT_PATH = "checkpoints/fer_attention_best.pt"
HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
INPUT_SIZE = 48          # matches FER2013 / training resolution
EMOTION_COLORS = {       # BGR colors for the bounding box, purely cosmetic
    "Angry": (0, 0, 255), "Disgust": (0, 128, 0), "Fear": (128, 0, 128),
    "Happy": (0, 215, 255), "Sad": (255, 0, 0), "Surprise": (0, 255, 255),
    "Neutral": (200, 200, 200),
}


# --------------------------------------------------------------------------- #
# Cached resource loaders (Streamlit re-runs the whole script on every
# interaction, so @st.cache_resource ensures the model/cascade are loaded
# only ONCE and reused across reruns/frames).
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_model(checkpoint_path: str) -> tuple[FERAttentionNet, list[str], bool]:
    """
    Loads FERAttentionNet. If a trained checkpoint exists, loads its weights
    and the class-name ordering saved during training. Otherwise falls back
    to a randomly-initialized model so the demo/UI can still be exercised
    end-to-end (with a clearly visible warning banner in the UI).
    """
    class_names = FERAttentionNet.EMOTIONS
    model = FERAttentionNet(num_classes=len(class_names))
    loaded_pretrained = False

    ckpt_file = Path(checkpoint_path)
    if ckpt_file.exists():
        checkpoint = torch.load(ckpt_file, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        class_names = checkpoint.get("class_names", class_names)
        loaded_pretrained = True

    model.eval()
    return model, class_names, loaded_pretrained


@st.cache_resource
def load_face_cascade(cascade_path: str) -> cv2.CascadeClassifier:
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        raise IOError(f"Could not load Haar Cascade from {cascade_path}")
    return cascade


# --------------------------------------------------------------------------- #
# Core per-frame processing pipeline (shared by both capture modes)
# --------------------------------------------------------------------------- #
def preprocess_face(face_gray: np.ndarray) -> torch.Tensor:
    """
    face_gray: (H, W) uint8 grayscale crop, any size.
    Returns:   (1, 1, 48, 48) float32 tensor, normalized to match training
               (Normalize(mean=0.5, std=0.5) -> roughly [-1, 1]).
    """
    resized = cv2.resize(face_gray, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    normalized = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
    tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)  # (1,1,48,48)
    return tensor


def process_frame(
    frame_bgr: np.ndarray,
    model: FERAttentionNet,
    gradcam: GradCAM,
    face_cascade: cv2.CascadeClassifier,
    class_names: list[str],
) -> tuple[np.ndarray, dict[str, float] | None]:
    """
    Runs the full detect -> classify -> Grad-CAM -> overlay pipeline on a
    single BGR frame.

    Returns:
        annotated_frame: (H, W, 3) BGR frame with bounding box, label, and
                          Grad-CAM heatmap overlaid on the (first) detected face.
        probs_dict: {emotion_name: probability} for the detected face, or
                    None if no face was found in this frame.
    """
    annotated = frame_bgr.copy()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )

    if len(faces) == 0:
        return annotated, None

    # For simplicity we process the LARGEST detected face (most likely the
    # main subject / closest to camera) -- extend to a loop over `faces` if
    # you need multi-person support.
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face_gray = gray[y:y + h, x:x + w]
    face_bgr = frame_bgr[y:y + h, x:x + w]

    face_tensor = preprocess_face(face_gray)
    heatmap, class_idx, probs = gradcam.generate(face_tensor, output_size=(h, w))

    emotion_label = class_names[class_idx]
    confidence = float(probs[class_idx])
    probs_dict = {name: float(p) for name, p in zip(class_names, probs)}

    # Overlay the Grad-CAM heatmap onto the cropped face region, then paste
    # that region back into the full frame.
    face_with_heatmap = GradCAM.overlay_heatmap(face_bgr, heatmap, alpha=0.45)
    annotated[y:y + h, x:x + w] = face_with_heatmap

    color = EMOTION_COLORS.get(emotion_label, (255, 255, 255))
    cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
    label_text = f"{emotion_label} ({confidence * 100:.1f}%)"
    (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(annotated, (x, y - th - 12), (x + tw + 6, y), color, -1)
    cv2.putText(annotated, label_text, (x + 3, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)

    return annotated, probs_dict


# --------------------------------------------------------------------------- #
# streamlit-webrtc video processor (Mode A: genuine real-time streaming)
# --------------------------------------------------------------------------- #
class FERVideoProcessor:
    """
    streamlit-webrtc calls `recv()` once per incoming video frame, on a
    background thread. We keep the latest probabilities in a thread-safe
    attribute (`self.latest_probs`) so the main Streamlit script (running on
    a different thread) can poll it and update the sidebar bar chart.
    """

    def __init__(self, model, gradcam, face_cascade, class_names):
        self.model = model
        self.gradcam = gradcam
        self.face_cascade = face_cascade
        self.class_names = class_names
        self.latest_probs: dict[str, float] | None = None
        self._lock = threading.Lock()

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        annotated, probs = process_frame(
            img, self.model, self.gradcam, self.face_cascade, self.class_names
        )
        if probs is not None:
            with self._lock:
                self.latest_probs = probs
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def get_latest_probs(self):
        with self._lock:
            return dict(self.latest_probs) if self.latest_probs else None


# --------------------------------------------------------------------------- #
# Streamlit UI
# --------------------------------------------------------------------------- #
def main():
    st.set_page_config(page_title="Explainable FER for HRI", layout="wide")
    st.title("🤖 Explainable Facial Emotion Recognition for Human-Robot Interaction")
    st.caption(
        "CNN + Spatial Attention + Grad-CAM — extends the CNN-based FER "
        "architecture of Raj & Demirkol (Scientific Reports, 2025) with an "
        "attention mechanism and built-in explainability."
    )

    model, class_names, loaded_pretrained = load_model(CHECKPOINT_PATH)
    face_cascade = load_face_cascade(HAAR_CASCADE_PATH)
    gradcam = GradCAM(model)

    if not loaded_pretrained:
        st.warning(
            f"⚠️ No trained checkpoint found at `{CHECKPOINT_PATH}`. The model is "
            "running with random weights, so predictions will be meaningless. "
            "Train it first with `python train.py --data_dir ./data`."
        )

    with st.sidebar:
        st.header("Settings")
        mode = st.radio(
            "Capture mode",
            ["Live Webcam (real-time, streamlit-webrtc)", "Snapshot (st.camera_input)"],
        )
        st.markdown("---")
        st.subheader("Live Emotion Probabilities")
        prob_placeholder = st.empty()

    # ------------------------------------------------------------------ #
    # Mode A: genuine real-time streaming via streamlit-webrtc
    # ------------------------------------------------------------------ #
    if mode.startswith("Live Webcam"):
        try:
            from streamlit_webrtc import webrtc_streamer, RTCConfiguration
        except ImportError:
            st.error(
                "This mode requires the `streamlit-webrtc` and `av` packages. "
                "Install with: `pip install streamlit-webrtc av`"
            )
            return

        rtc_configuration = RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        )

        ctx = webrtc_streamer(
            key="fer-stream",
            video_processor_factory=lambda: FERVideoProcessor(
                model, gradcam, face_cascade, class_names
            ),
            rtc_configuration=rtc_configuration,
            media_stream_constraints={"video": True, "audio": False},
        )

        # Poll the processor's latest probabilities and update the sidebar
        # chart while the stream is active.
        if ctx.state.playing:
            placeholder_refresh_loop(ctx, prob_placeholder)
        else:
            prob_placeholder.info("Click START above to begin streaming.")

    # ------------------------------------------------------------------ #
    # Mode B: single-shot snapshot via st.camera_input (no extra deps)
    # ------------------------------------------------------------------ #
    else:
        img_file = st.camera_input("Take a photo")
        if img_file is not None:
            file_bytes = np.frombuffer(img_file.getvalue(), dtype=np.uint8)
            frame_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            annotated, probs = process_frame(
                frame_bgr, model, gradcam, face_cascade, class_names
            )
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

            col1, col2 = st.columns([2, 1])
            with col1:
                st.image(annotated_rgb, caption="Detection + Grad-CAM overlay",
                          use_container_width=True)
            with col2:
                if probs is not None:
                    st.bar_chart(probs)
                    top_emotion = max(probs, key=probs.get)
                    st.metric("Predicted emotion", top_emotion, f"{probs[top_emotion]*100:.1f}%")
                else:
                    st.warning("No face detected. Try adjusting lighting/position.")
            prob_placeholder.bar_chart(probs) if probs else prob_placeholder.info("No face detected.")


def placeholder_refresh_loop(ctx, prob_placeholder, max_updates: int = 10_000, interval: float = 0.5):
    """
    While the WebRTC stream is playing, periodically pull the latest
    probabilities from the background video processor and refresh the
    sidebar bar chart. Streamlit's autorefresh isn't built-in for arbitrary
    background threads, so we do a light polling loop bounded by
    `max_updates` to avoid running forever in a single script execution.
    """
    processor = ctx.video_processor
    if processor is None:
        prob_placeholder.info("Starting camera...")
        return

    for _ in range(max_updates):
        if not ctx.state.playing:
            break
        probs = processor.get_latest_probs()
        if probs is not None:
            prob_placeholder.bar_chart(probs)
        time.sleep(interval)


if __name__ == "__main__":
    main()
