"""
PneumoScan AI - TB Severity Detection Backend
==============================================
Pipeline:
  1. Binary prediction: TB vs No-TB  (DenseNet121)
  2. If TB detected → Grad-CAM heatmap generation
  3. Severity Engine: pixel-based lesion analysis
  4. Multi-class output: Clear / Latent / Mild / Moderate / Severe
"""

import os
import io
import ast
import base64
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image
import cv2

from severity_engine import analyze_heatmap, compute_gradcam_heatmap

app = Flask(__name__, static_folder='static')
CORS(app)

MODEL_PATH = "tb_densenet121_final_model.h5"
IMG_SIZE = 224
model = None

# ─── Model Loading ────────────────────────────────────────────────────────────

def load_model():
    global model
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(MODEL_PATH)
        print("✅ Model loaded:", MODEL_PATH)
    except Exception as e:
        print(f"⚠️  Model not loaded (demo mode): {e}")
        model = None

# ─── Image Preprocessing ──────────────────────────────────────────────────────

def preprocess(image_bytes: bytes) -> np.ndarray:
    """Preprocess image to model input format."""
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)

def image_to_b64(image_bytes: bytes, size=(224, 224)) -> str:
    pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    pil = pil.resize(size)
    buf = io.BytesIO()
    pil.save(buf, format='JPEG', quality=90)
    return base64.b64encode(buf.getvalue()).decode('utf-8')

def heatmap_to_overlay_b64(heatmap_norm: np.ndarray, image_bytes: bytes) -> str:
    """Render colored Grad-CAM overlaid on original image."""
    arr = np.frombuffer(image_bytes, np.uint8)
    orig = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if orig is None:
        pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        orig = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    orig = cv2.resize(orig, (IMG_SIZE, IMG_SIZE))
    orig_rgb = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)

    heatmap_resized = cv2.resize(heatmap_norm, (IMG_SIZE, IMG_SIZE))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(orig_rgb, 0.55, heatmap_rgb, 0.45, 0)

    _, buf = cv2.imencode('.jpg', cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf).decode('utf-8')

def raw_heatmap_to_b64(heatmap_norm: np.ndarray) -> str:
    """Return pure heatmap (no overlay) as base64."""
    h = cv2.resize(heatmap_norm, (IMG_SIZE, IMG_SIZE))
    h_uint8 = np.uint8(255 * h)
    colored = cv2.applyColorMap(h_uint8, cv2.COLORMAP_JET)
    _, buf = cv2.imencode('.jpg', colored)
    return base64.b64encode(buf).decode('utf-8')

def draw_lesion_boxes(image_bytes: bytes, foci: list) -> str:
    """Draw detected lesion bounding boxes on original image."""
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    colors = [(255, 71, 87), (255, 165, 2), (255, 127, 80), (200, 100, 255)]
    for i, focus in enumerate(foci):
        b = focus["bbox"]
        color = colors[i % len(colors)]
        cv2.rectangle(img, (b["x"], b["y"]), (b["x"]+b["w"], b["y"]+b["h"]), color, 2)
        label = f"L{i+1} {focus['area_pct']}%"
        cv2.putText(img, label, (b["x"], b["y"]-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

    _, buf = cv2.imencode('.jpg', img)
    return base64.b64encode(buf).decode('utf-8')

# ─── Demo Mode (no model) ─────────────────────────────────────────────────────

def demo_prediction(image_bytes: bytes) -> dict:
    """Return simulated realistic prediction for demo mode."""
    import random, hashlib
    # Use image bytes hash for deterministic result
    seed = int(hashlib.md5(image_bytes[:512]).hexdigest()[:8], 16) % 1000
    rng = random.Random(seed)
    tb_prob = rng.uniform(0.55, 0.97)
    normal_prob = 1 - tb_prob

    # Simulate a heatmap
    fake_heatmap = np.zeros((224, 224), dtype=np.float32)
    num_blobs = rng.randint(1, 4)
    for _ in range(num_blobs):
        cx = rng.randint(40, 180)
        cy = rng.randint(50, 180)
        r = rng.randint(20, 60)
        y_grid, x_grid = np.ogrid[:224, :224]
        dist = np.sqrt((x_grid - cx)**2 + (y_grid - cy)**2)
        blob = np.clip(1 - dist / r, 0, 1) * rng.uniform(0.6, 1.0)
        fake_heatmap = np.maximum(fake_heatmap, blob)

    severity = analyze_heatmap(fake_heatmap, tb_prob)

    orig_b64 = image_to_b64(image_bytes)
    heatmap_overlay_b64 = None
    heatmap_raw_b64 = raw_heatmap_to_b64(fake_heatmap)

    return {
        "probabilities": {"Normal": round(normal_prob*100, 2), "Tuberculosis": round(tb_prob*100, 2)},
        "tb_prob": tb_prob,
        "original_image": orig_b64,
        "heatmap_overlay": heatmap_overlay_b64,
        "heatmap_raw": heatmap_raw_b64,
        "lesion_boxes": None,
        "severity": severity,
        "model_loaded": False
    }

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/api/status')
def status():
    return jsonify({
        "model_loaded": model is not None,
        "model_path": MODEL_PATH,
        "img_size": IMG_SIZE,
        "architecture": "DenseNet121",
        "auc_score": 0.9858,
        "severity_classes": ["Clear", "Latent TB", "Mild Active TB", "Moderate Active TB", "Severe Active TB"],
        "version": "2.0"
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files['file']
    if not file.filename:
        return jsonify({"error": "Empty file"}), 400

    try:
        image_bytes = file.read()

        # ── DEMO MODE ──
        if model is None:
            result = demo_prediction(image_bytes)
            result["disclaimer"] = "DEMO MODE — Load tb_densenet121_final_model.h5 for real predictions."
            return jsonify(result)

        # ── REAL INFERENCE ──
        processed = preprocess(image_bytes)
        import tensorflow as tf
        # Use direct __call__ to avoid input_layer name mismatch with .predict()
        raw_out = model(tf.cast(processed, tf.float32), training=False)
        # raw_out may be a tensor or a list/tuple — normalise to flat numpy array
        if isinstance(raw_out, (list, tuple)):
            preds = np.concatenate([np.array(x).flatten() for x in raw_out])
        else:
            preds = np.array(raw_out).flatten()
        normal_prob = float(preds[0])
        tb_prob = float(preds[1])

        orig_b64 = image_to_b64(image_bytes)

        # Generate Grad-CAM heatmap
        heatmap_norm = compute_gradcam_heatmap(model, processed)

        # Resize heatmap to 224×224
        heatmap_resized = cv2.resize(heatmap_norm, (IMG_SIZE, IMG_SIZE))

        # Severity analysis
        severity = analyze_heatmap(heatmap_resized, tb_prob)

        # Render visuals
        heatmap_overlay_b64 = heatmap_to_overlay_b64(heatmap_resized, image_bytes)
        heatmap_raw_b64 = raw_heatmap_to_b64(heatmap_resized)
        lesion_boxes_b64 = draw_lesion_boxes(image_bytes, severity["foci"]) if severity["foci"] else None

        return jsonify({
            "probabilities": {
                "Normal": round(normal_prob * 100, 2),
                "Tuberculosis": round(tb_prob * 100, 2)
            },
            "tb_prob": round(tb_prob, 4),
            "original_image": orig_b64,
            "heatmap_overlay": heatmap_overlay_b64,
            "heatmap_raw": heatmap_raw_b64,
            "lesion_boxes": lesion_boxes_b64,
            "severity": severity,
            "model_loaded": True,
            "disclaimer": "AI screening tool only. Not a substitute for clinical diagnosis."
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    load_model()
    print("🚀 PneumoScan AI v2 → http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)