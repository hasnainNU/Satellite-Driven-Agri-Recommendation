"""
app.py
------
AgriPredict KPK Edition — Flask Web Application

Routes:
  GET  /              → Serves the main map dashboard
  POST /predict       → Accepts lat/lon, returns crop prediction JSON
  GET  /validate      → Returns KP CRS / PARC validation for a district
  GET  /health        → Health check endpoint

Startup:
  Loads scaler.pkl + label_encoder.pkl + logreg.pkl from models/ at boot.
  Satellite API calls happen per-request (~1–2s); model inference is microseconds.
"""

import os
import sys
import json
import time
import logging

from flask import Flask, request, jsonify, render_template_string

import joblib
import numpy as np

# Local modules
sys.path.insert(0, os.path.dirname(__file__))
from fetch_satellite_data import fetch_satellite_data
from kpcrs_validation     import get_district, get_agro_zone, get_validation_crops

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

# ── Model loading (once at startup) ──────────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

def load_models():
    required = ["scaler.pkl", "label_encoder.pkl", "logreg.pkl"]
    for f in required:
        path = os.path.join(MODELS_DIR, f)
        if not os.path.exists(path):
            log.error(f"Missing model file: {path}")
            log.error("Run: python build_custom_dataset.py && python main.py first.")
            sys.exit(1)

    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    le     = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
    model  = joblib.load(os.path.join(MODELS_DIR, "logreg.pkl"))
    log.info(f"Models loaded — {len(le.classes_)} crops: {list(le.classes_)}")
    return scaler, le, model

scaler, label_encoder, logreg_model = load_models()

FEATURE_ORDER = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "soc", "elevation"]

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    # index.html lives next to app.py (not in a static/ subfolder)
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body: { "lat": float, "lon": float }

    Returns:
    {
      "prediction":   "Apple",
      "confidence":   0.87,
      "alternatives": [{"crop": "Peach", "confidence": 0.08}, ...],
      "features":     { N, P, K, temperature, humidity, ph, rainfall, soc, elevation },
      "district":     "Swat",
      "zone":         { zone_id, zone_name, zone_desc, zone_color },
      "model":        "Logistic Regression",
      "elapsed_ms":   1240
    }
    """
    t0 = time.time()

    body = request.get_json(silent=True) or {}
    lat  = body.get("lat")
    lon  = body.get("lon")

    if lat is None or lon is None:
        return jsonify({"error": "lat and lon are required"}), 400

    try:
        lat = float(lat)
        lon = float(lon)
    except (ValueError, TypeError):
        return jsonify({"error": "lat and lon must be numbers"}), 400

    # ── Strict KPK province check via Nominatim reverse geocoding ────────────
    # The old bounding box (30–37°N, 69–75°E) incorrectly accepted GB, Punjab,
    # and parts of Afghanistan. We now verify the province name explicitly.
    try:
        import requests as _req
        _headers = {"User-Agent": "AgriPredict-KPK/1.0 (crop prediction research)"}
        _params  = {"lat": lat, "lon": lon, "format": "json", "addressdetails": 1, "zoom": 10}
        _resp    = _req.get("https://nominatim.openstreetmap.org/reverse",
                            params=_params, headers=_headers, timeout=8)
        _resp.raise_for_status()
        _addr    = _resp.json().get("address", {})
        _state   = (_addr.get("state") or _addr.get("province") or "")
        _state_lower = _state.lower()
        # Nominatim often returns the Urdu name "خیبر پختونخوا" for KPK —
        # .lower() doesn't help with Arabic script so we check both scripts.
        _KPK_NAMES_EN = {"khyber pakhtunkhwa", "kpk", "kp", "khyber-pakhtunkhwa",
                         "pakhtunkhwa", "north west frontier province", "nwfp"}
        _KPK_NAMES_UR = {"خیبر پختونخوا", "خیبر پختون خوا", "خیبر پختونخواہ"}
        _is_kpk = (
            any(k in _state_lower for k in _KPK_NAMES_EN) or
            any(k in _state      for k in _KPK_NAMES_UR)
        )
        if not _is_kpk:
            friendly = _addr.get("state") or _addr.get("country") or "outside KPK"
            log.info(f"Rejected non-KPK coordinate: lat={lat}, lon={lon}, state='{_state}'")
            return jsonify({
                "error": f"This location appears to be in {friendly}, not Khyber Pakhtunkhwa. "
                         f"AgriPredict is calibrated for KPK crops only."
            }), 400
    except Exception as _geo_err:
        log.warning(f"Province check failed ({_geo_err}), falling back to bounding box")
        # Fallback: tight KPK-only bounding box (excludes GB, Punjab, Afghanistan)
        if not (31.0 <= lat <= 36.5 and 69.8 <= lon <= 74.2):
            return jsonify({"error": "This location appears to be outside KPK, Pakistan. AgriPredict only works within Khyber Pakhtunkhwa. Please select agricultural land inside KPK."}), 400

    log.info(f"Predict request: lat={lat}, lon={lon}")

    # 1. Fetch satellite + soil data
    try:
        features = fetch_satellite_data(lat, lon)
    except Exception as e:
        log.error(f"Satellite fetch failed: {e}")
        return jsonify({"error": f"Satellite data unavailable: {str(e)}"}), 502

    # ── Elevation sanity check — above agricultural ceiling ──────────────────
    # KPK's highest farmland is ~2800m (Chitral valley potatoes).
    # Above 3000m is glaciers, bare rock, or high-altitude scree — not farmable.
    if features.get("elevation", 0) > 3000:
        log.info(f"Rejected high-elevation point: {features['elevation']}m at lat={lat}, lon={lon}")
        return jsonify({
            "error": f"🏔️ This location is at {int(features['elevation'])}m elevation — this is mountain or glacier terrain above KPK's agricultural ceiling (3000m). "
                     f"No crops are grown at this altitude. Please select a valley, plain, or lower-elevation area instead."
        }), 400

    # 2. Build feature vector in correct order
    X = np.array([[features[f] for f in FEATURE_ORDER]])
    X_scaled = scaler.transform(X)

    # 3. Predict
    proba      = logreg_model.predict_proba(X_scaled)[0]
    top_idx    = np.argsort(proba)[::-1]
    top_crop   = label_encoder.classes_[top_idx[0]]
    top_conf   = float(proba[top_idx[0]])

    alternatives = [
        {"crop": label_encoder.classes_[i], "confidence": round(float(proba[i]), 4)}
        for i in top_idx[1:4]
    ]

    # 4. Reverse geocode → district → zone
    district = get_district(lat, lon)
    zone     = get_agro_zone(lat, lon, district)

    elapsed = int((time.time() - t0) * 1000)
    log.info(f"Prediction: {top_crop} ({top_conf*100:.1f}%) | district={district} | {elapsed}ms")

    return jsonify({
        "prediction":   top_crop,
        "confidence":   round(top_conf, 4),
        "alternatives": alternatives,
        "features":     {k: round(v, 3) for k, v in features.items()},
        "district":     district,
        "zone":         zone,
        "model":        "Logistic Regression",
        "elapsed_ms":   elapsed,
    })


@app.route("/validate")
def validate():
    """
    GET /validate?district=Swat
    Returns KP CRS / PARC crop validation data for the given district.
    """
    district = request.args.get("district", "").strip()
    if not district:
        return jsonify({"error": "district parameter required"}), 400

    result = get_validation_crops(district)
    return jsonify(result)


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "crops":  list(label_encoder.classes_),
        "model":  "Logistic Regression",
    })


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port  = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("DEBUG", "false").lower() == "true"
    log.info(f"Starting AgriPredict KPK on port {port} (debug={debug})")
    app.run(host="0.0.0.0", port=port, debug=debug)
