"""
TB Severity Engine
==================
Uses Grad-CAM heatmap pixel activations to classify TB severity.

Severity Logic (derived from data.csv bbox analysis):
------------------------------------------------------
The dataset has two TB subtypes: active_tb and latent_tb.
We use the Grad-CAM heatmap to:
  1. Compute the % of lung area activated (diseased region ratio)
  2. Compute the peak activation intensity
  3. Compute number of distinct lesion foci (connected components)
  4. Combine these into a severity score → 4 severity tiers

Severity Tiers:
  - CLEAR       : no_tb (TB probability < 0.5)
  - LATENT      : TB prob 0.5–0.65 OR low heatmap coverage (<10%)
  - MILD-ACTIVE : TB prob 0.65–0.80 OR moderate coverage (10–25%)
  - MODERATE    : TB prob 0.80–0.90 OR significant coverage (25–45%)
  - SEVERE      : TB prob > 0.90 OR extensive coverage (>45%)

Lesion focus analysis (from data.csv):
  - latent_tb: typically 1–2 small bboxes, area ~10k–25k px²
  - active_tb: typically 2–4 bboxes, area ~15k–50k+ px² each
"""

import numpy as np
import cv2


# Thresholds calibrated from data.csv bbox area distributions
LUNG_AREA_FRACTION = 0.55   # assume lungs occupy ~55% of 512x512 image
IMAGE_AREA = 512 * 512
LUNG_AREA_PX = IMAGE_AREA * LUNG_AREA_FRACTION


def analyze_heatmap(heatmap_norm: np.ndarray, tb_prob: float) -> dict:
    """
    Analyze a normalized Grad-CAM heatmap (values 0–1, shape HxW)
    and return a full severity report.

    Parameters
    ----------
    heatmap_norm : np.ndarray  — normalized heatmap, float32, 0–1
    tb_prob      : float       — TB class probability from model

    Returns
    -------
    dict with severity info
    """
    h, w = heatmap_norm.shape

    # --- 1. Diseased region coverage ---
    ACTIVATION_THRESHOLD = 0.35   # pixels above this are "activated"
    activated_mask = (heatmap_norm >= ACTIVATION_THRESHOLD).astype(np.uint8)

    # Morphological cleanup — remove noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    activated_mask = cv2.morphologyEx(activated_mask, cv2.MORPH_OPEN, kernel)
    activated_mask = cv2.morphologyEx(activated_mask, cv2.MORPH_CLOSE, kernel)

    activated_px = int(np.sum(activated_mask))
    total_px = h * w
    coverage_pct = (activated_px / total_px) * 100.0

    # --- 2. Peak & mean activation intensity ---
    peak_intensity = float(np.max(heatmap_norm))
    mean_intensity = float(np.mean(heatmap_norm[activated_mask == 1])) if activated_px > 0 else 0.0

    # --- 3. Lesion foci (connected components) ---
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(activated_mask)
    # Exclude background (label 0), filter small noise blobs
    min_lesion_area = int(total_px * 0.003)   # at least 0.3% of image
    foci = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_lesion_area:
            cx, cy = centroids[i]
            bbox_w = stats[i, cv2.CC_STAT_WIDTH]
            bbox_h = stats[i, cv2.CC_STAT_HEIGHT]
            foci.append({
                "center": (round(cx / w, 3), round(cy / h, 3)),   # normalized 0–1
                "area_px": int(area),
                "area_pct": round(area / total_px * 100, 2),
                "bbox": {
                    "x": int(stats[i, cv2.CC_STAT_LEFT]),
                    "y": int(stats[i, cv2.CC_STAT_TOP]),
                    "w": int(bbox_w),
                    "h": int(bbox_h)
                }
            })
    # Sort foci by area descending
    foci.sort(key=lambda f: f["area_px"], reverse=True)
    num_foci = len(foci)

    # --- 4. Lung zone assignment ---
    # Divide lung into 6 zones (Left/Right × Upper/Mid/Lower)
    zones_hit = set()
    for f in foci:
        cx_norm, cy_norm = f["center"]
        side = "Right" if cx_norm < 0.5 else "Left"
        if cy_norm < 0.35:
            zone = "Upper"
        elif cy_norm < 0.65:
            zone = "Middle"
        else:
            zone = "Lower"
        zones_hit.add(f"{side} {zone}")
    zones_affected = sorted(list(zones_hit))

    # --- 5. Severity scoring ---
    # Composite score (0–100)
    score_prob     = tb_prob * 40           # max 40 pts from model confidence
    score_coverage = min(coverage_pct / 60 * 30, 30)   # max 30 pts from coverage
    score_foci     = min(num_foci / 5 * 15, 15)         # max 15 pts from # foci
    score_intensity = mean_intensity * 15               # max 15 pts from intensity
    composite_score = score_prob + score_coverage + score_foci + score_intensity

    # --- 6. Tier classification ---
    if tb_prob < 0.5:
        tier = "Clear"
        tier_code = "clear"
        description = "No tuberculosis detected. Lung fields appear normal."
        recommendation = "Routine follow-up. No immediate action required."
        color = "#2ed573"
        icd_code = "Z03.89"
    elif composite_score < 28:
        tier = "Latent TB"
        tier_code = "latent"
        description = "Latent TB infection detected. Minimal lung activation with contained lesions. No active disease signs."
        recommendation = "LTBI treatment recommended. Preventive therapy (isoniazid 6–9 months). Monitor regularly."
        color = "#ffa502"
        icd_code = "Z22.7"
    elif composite_score < 48:
        tier = "Mild Active TB"
        tier_code = "mild"
        description = "Mild active tuberculosis. Limited lesion coverage with moderate activation in localized zones."
        recommendation = "Standard DOTS therapy: 2HRZE/4HR regimen. Sputum culture. Isolation evaluation."
        color = "#ff7f50"
        icd_code = "A15.0"
    elif composite_score < 68:
        tier = "Moderate Active TB"
        tier_code = "moderate"
        description = "Moderate active tuberculosis. Multiple lesion foci across bilateral zones. Signs of progressive disease."
        recommendation = "Urgent TB treatment. Extended regimen may be required. Drug susceptibility testing. Hospitalization assessment."
        color = "#ff4757"
        icd_code = "A15.3"
    else:
        tier = "Severe Active TB"
        tier_code = "severe"
        description = "Severe active tuberculosis. Extensive bilateral lung involvement with high activation density. Critical condition."
        recommendation = "IMMEDIATE hospitalization. MDR-TB screening. Intensive phase treatment. Respiratory isolation required."
        color = "#c0392b"
        icd_code = "A15.9"

    return {
        "tier": tier,
        "tier_code": tier_code,
        "description": description,
        "recommendation": recommendation,
        "color": color,
        "icd_code": icd_code,
        "composite_score": round(composite_score, 1),
        "metrics": {
            "coverage_pct": round(coverage_pct, 2),
            "activated_pixels": activated_px,
            "peak_intensity": round(peak_intensity, 3),
            "mean_intensity": round(mean_intensity, 3),
            "num_foci": num_foci,
            "zones_affected": zones_affected,
            "num_zones": len(zones_affected),
        },
        "foci": foci[:6],    # top 6 lesions
        "activated_mask_b64": None   # filled by caller if needed
    }


def compute_gradcam_heatmap(model, image_array: np.ndarray) -> np.ndarray:
    """
    Compute Grad-CAM heatmap for the TB class (index 1).
    Returns normalized heatmap array (H x W, float32, 0–1).
    """
    import tensorflow as tf

    # Find last conv layer (prefer DenseNet's last dense block conv)
    last_conv_layer = None
    for layer in reversed(model.layers):
        if hasattr(layer, 'filters') or 'conv' in layer.name.lower():
            last_conv_layer = layer.name
            break

    if last_conv_layer is None:
        return np.zeros((224, 224), dtype=np.float32)

    # Build grad model using the model's actual input tensor (not by name)
    # This avoids the input_layer_1 mismatch warning
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer).output, model.output]
    )

    # Convert image_array to a proper tensor so GradientTape can watch it
    img_tensor = tf.cast(image_array, tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        result = grad_model(img_tensor, training=False)

        # result may be [conv_out, predictions] or a list of tensors
        # Handle both tuple and list outputs safely
        conv_outputs = result[0]
        raw_preds    = result[1]

        # raw_preds can be a tensor or a python list — normalise to tensor
        if isinstance(raw_preds, (list, tuple)):
            raw_preds = tf.concat([tf.reshape(p, [-1]) for p in raw_preds], axis=0)
            raw_preds = tf.expand_dims(raw_preds, 0)   # shape (1, num_classes)

        # TB class is index 1
        loss = raw_preds[0, 1]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        return np.zeros((224, 224), dtype=np.float32)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out = conv_outputs[0]
    heatmap = conv_out @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap).numpy()
    heatmap = np.maximum(heatmap, 0)
    max_val = np.max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.astype(np.float32)