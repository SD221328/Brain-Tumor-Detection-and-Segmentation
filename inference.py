"""
Shared inference logic for the Brain Tumor Detection app.
Used by both app.py (Flask) and streamlit_app.py (Streamlit).
"""

import os
import io
import numpy as np
from PIL import Image

# --- Config -----------------------------------------------------------
IMG_SIZE = 128                      # must match training (IMG_SIZE in notebook)
DISPLAY_SIZE = 320                  # upsampled size for viewer overlays
MODEL_PATH = os.path.join("model", "best_cnn_brats2020.h5")
UNET_MODEL_PATH = os.path.join("model", "best_unet_brats2020.h5")

# Whole-tumor area (% of slice) -> size classification / risk level.
# Adjust thresholds to match your own severity analysis if you have one.
SEVERITY_BANDS = [
    (0.0, "No Tumor", "Minimal"),
    (1.0, "Small", "Low"),
    (4.0, "Medium", "Moderate"),
    (10.0, "Large", "High"),
    (100.0, "Extensive", "Critical"),
]
RISK_RECOMMENDATIONS = {
    "Minimal": "Annual surveillance MRI",
    "Low": "Monitor with regular imaging (6-12 months)",
    "Moderate": "Follow-up MRI in 3-6 months recommended",
    "High": "HIGH PRIORITY: Neurosurgical consultation recommended",
    "Critical": "URGENT: Immediate neurosurgical consultation",
}

# --- Lazy model load ----------------------------------------------------
_model = None
_model_error = None
_unet_model = None
_unet_error = None


def get_model():
    """Load the classifier (CNN) Keras model once and cache it."""
    global _model, _model_error
    if _model is not None or _model_error is not None:
        return _model
    try:
        import tensorflow as tf
        if not os.path.exists(MODEL_PATH):
            _model_error = (
                f"Model file not found at '{MODEL_PATH}'. "
                f"Export it from your notebook with "
                f"model.save('{MODEL_PATH}') and place it in the model/ folder."
            )
            return None
        _model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    except Exception as e:  # noqa: BLE001
        _model_error = f"Failed to load model: {e}"
    return _model


def get_unet_model():
    """Load the U-Net segmentation model once and cache it. Optional —
    the app still works for classification-only if this isn't present."""
    global _unet_model, _unet_error
    if _unet_model is not None or _unet_error is not None:
        return _unet_model
    try:
        import tensorflow as tf
        if not os.path.exists(UNET_MODEL_PATH):
            _unet_error = (
                f"Segmentation model not found at '{UNET_MODEL_PATH}'. "
                f"Copy 'best_unet_brats2020.h5' from your notebook into model/ "
                f"to enable tumor localization and Grad-CAM."
            )
            return None
        _unet_model = tf.keras.models.load_model(UNET_MODEL_PATH, compile=False)
    except Exception as e:  # noqa: BLE001
        _unet_error = f"Failed to load segmentation model: {e}"
    return _unet_model


def get_model_status():
    """Return current load status/errors without forcing a (re)load attempt."""
    return {
        "model_loaded": _model is not None,
        "error": _model_error,
        "segmentation_loaded": _unet_model is not None,
        "segmentation_error": _unet_error,
    }


def preprocess_image(file_bytes: bytes) -> np.ndarray:
    """
    Mirrors the notebook's preprocessing:
    - grayscale
    - resize to IMG_SIZE x IMG_SIZE
    - normalize to [0, 1]
    - shape -> (1, H, W, 1)
    """
    img = Image.open(io.BytesIO(file_bytes)).convert("L")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = arr[np.newaxis, ..., np.newaxis]  # (1, H, W, 1)
    return arr


def gray01_to_rgb_image(arr01: np.ndarray, size: int = DISPLAY_SIZE) -> Image.Image:
    """(H,W) float32 in [0,1] -> upsampled RGB PIL image."""
    img = Image.fromarray((arr01 * 255).astype(np.uint8), mode="L").convert("RGB")
    return img.resize((size, size), Image.BILINEAR)


def severity_from_area_pct(area_pct: float):
    """Map % of slice covered by the whole-tumor mask -> (size_class, risk_level)."""
    size_class, risk_level = "No Tumor", "Minimal"
    for threshold, sc, rl in SEVERITY_BANDS:
        if area_pct >= threshold:
            size_class, risk_level = sc, rl
    return size_class, risk_level


def classify(x: np.ndarray):
    """Run the classifier. Returns dict or raises if model unavailable."""
    model = get_model()
    if model is None:
        raise RuntimeError(_model_error or "Classifier model not available.")

    prob = float(model.predict(x, verbose=0)[0][0])  # P(tumor)
    has_tumor = prob >= 0.5
    confidence = prob if has_tumor else (1 - prob)
    return {
        "has_tumor": has_tumor,
        "label": "Tumor Detected" if has_tumor else "No Tumor Detected",
        "raw_probability": prob,
        "confidence": round(confidence * 100, 1),
    }


def run_segmentation(x: np.ndarray):
    """
    Runs the U-Net on the preprocessed slice and builds:
    - a red-mask overlay PIL image
    - area/severity stats
    Returns None if the segmentation model isn't available.
    """
    unet = get_unet_model()
    if unet is None:
        return None

    mask_prob = unet.predict(x, verbose=0)[0, ..., 0]     # (H, W) in [0,1]
    mask_bin = (mask_prob > 0.5).astype(np.float32)

    area_pct = float(mask_bin.mean() * 100)
    size_class, risk_level = severity_from_area_pct(area_pct)

    base_rgb = np.stack([x[0, ..., 0]] * 3, axis=-1)
    red_layer = np.zeros_like(base_rgb)
    red_layer[..., 0] = 1.0
    alpha = (mask_bin * 0.45)[..., np.newaxis]
    overlay = base_rgb * (1 - alpha) + red_layer * alpha
    overlay_img = Image.fromarray((overlay * 255).astype(np.uint8)).resize(
        (DISPLAY_SIZE, DISPLAY_SIZE), Image.NEAREST
    )

    return {
        "overlay_image": overlay_img,
        "area_pct": round(area_pct, 2),
        "size_classification": size_class,
        "risk_level": risk_level,
        "recommendation": RISK_RECOMMENDATIONS[risk_level],
    }


def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        if "conv2d" in layer.__class__.__name__.lower():
            return layer.name
    return None


def run_gradcam(x: np.ndarray):
    """
    Grad-CAM on the classifier's last conv layer, highlighting what drove
    the tumor/healthy decision. Returns None if unavailable.
    """
    model = get_model()
    if model is None:
        return None

    try:
        import tensorflow as tf

        layer_name = find_last_conv_layer(model)
        if layer_name is None:
            return None

        grad_model = tf.keras.models.Model(
            [model.inputs], [model.get_layer(layer_name).output, model.output]
        )

        x_tensor = tf.convert_to_tensor(x)
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(x_tensor)
            loss = predictions[:, 0]

        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()

        heatmap_img = Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
            (DISPLAY_SIZE, DISPLAY_SIZE), Image.BILINEAR
        )
        heatmap_arr = np.asarray(heatmap_img, dtype=np.float32) / 255.0

        # Simple "jet-like" colormap without extra dependencies:
        # blue (low) -> cyan -> yellow -> red (high)
        r = np.clip(1.5 - np.abs(4 * heatmap_arr - 3), 0, 1)
        g = np.clip(1.5 - np.abs(4 * heatmap_arr - 2), 0, 1)
        b = np.clip(1.5 - np.abs(4 * heatmap_arr - 1), 0, 1)
        heat_rgb = np.stack([r, g, b], axis=-1)

        base_img = gray01_to_rgb_image(x[0, ..., 0])
        base_arr = np.asarray(base_img, dtype=np.float32) / 255.0

        blended = base_arr * 0.5 + heat_rgb * 0.5
        blended_img = Image.fromarray((blended * 255).astype(np.uint8))

        return {"overlay_image": blended_img, "layer": layer_name}
    except Exception:  # noqa: BLE001
        return None
