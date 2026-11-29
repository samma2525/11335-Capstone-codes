#!/usr/bin/env python3
"""
LAPTOP SERVER - runs your burn AI and talks to the Raspberry Pi.

Put this file in the SAME folder as burn_model_best.keras, then run:
    pip install flask pillow numpy tensorflow
    python laptop_server.py

(You can also paste it into a Jupyter cell on your laptop and run it.)
"""
import threading
import time

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request
from PIL import Image
from werkzeug.serving import make_server

# ======================= SETTINGS =======================
MODEL_PATH = "burn_model_best.keras"      # the file you downloaded from Colab
IMG_SIZE = (300, 300)                     # same as your notebook
SIGMA = 0.3                               # sensor accuracy in C (same as your notebook)
CLASS_NAMES = ["1st degree", "2nd degree", "3rd degree"]

# dT = T_burn - T_healthy  (same ranges as your notebook)
RANGES = {
    "1st degree": (0.5, 2.0),
    "2nd degree": (-2.5, 0.5),
    "3rd degree": (-5.0, -2.5),
}

# Hospital part (you said you will work on it later). Change these when ready.
HOSPITAL = {
    "text": "Go to the nearest hospital now.",
    "phone": "123",     # placeholder: replace with the real hospital number
}

# ======================= FIRST AID TEXT (from your notebook) =======================
BURN_INSTRUCTIONS = {
    "1st degree": {
        "actions": [
            "Cool with cool running water for 20 minutes.",
            "Remove tight items such as rings, watches, and belts before swelling starts.",
            "Apply soothing moisturizer or aloe vera after cooling, only if the skin is intact.",
        ],
        "do_not": [
            "Do not apply ice directly to the skin.",
            "Do not apply butter, oils, or toothpaste.",
        ],
    },
    "2nd degree": {
        "actions": [
            "Cool gently with cool running water for 20 minutes, while preventing hypothermia.",
            "Remove jewelry and loose clothing, but do not remove fabric stuck to the wound.",
            "Cover loosely with a sterile, non-stick dressing or clean cling film laid lengthwise.",
            "Seek medical assessment, especially for large burns or burns affecting sensitive areas.",
        ],
        "do_not": [
            "Never pop or drain blisters.",
            "Do not use fluffy cotton balls.",
            "Do not place adhesive bandages directly over blisters.",
            "Do not remove clothing stuck to the burn.",
        ],
    },
    "3rd degree": {
        "actions": [
            "Call emergency services immediately.",
            "Cover loosely with a clean, dry sterile cloth or sheet.",
            "Elevate burned limbs above heart level if possible.",
            "Keep the person warm and monitor breathing and signs of shock.",
        ],
        "do_not": [
            "Do not immerse severe burns in cold water.",
            "Do not remove charred or stuck clothing.",
            "Do not apply creams or ointments.",
            "Do not delay emergency medical treatment.",
        ],
    },
}

# ======================= LOAD THE MODEL (once) =======================
print("Loading model... (this can take a little while)")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("Model loaded. Output shape:", model.output_shape)


# ======================= THE AI (same logic as your notebook) =======================
def soft_in_range(x, lo, hi, s=SIGMA):
    sig = lambda z: 1 / (1 + np.exp(-z))
    return sig((x - lo) / s) * sig((hi - x) / s)


def temp_scores(dT):
    return np.array([soft_in_range(dT, *RANGES[n]) for n in CLASS_NAMES])


def analyze(image, t_burn, t_healthy):
    dT = t_burn - t_healthy

    # image model: raw 0-255 pixels, no /255, 300x300 (same as training)
    img = image.convert("RGB").resize(IMG_SIZE, Image.NEAREST)
    x = np.expand_dims(np.array(img, dtype="float32"), 0)
    img_probs = model.predict(x, verbose=0)[0]

    # temperature + fusion
    t_sc = temp_scores(dT)
    temp_ok = t_sc.sum() > 0.05
    fused = img_probs * (t_sc + 1e-3)
    fused = fused / fused.sum()
    idx = int(np.argmax(fused))
    degree = CLASS_NAMES[idx]

    warning = ""
    if not temp_ok:
        warning = "Temperature is outside burn ranges. Re-measure. Result uses the photo only."
    elif int(np.argmax(img_probs)) != idx:
        warning = "Temperature changed the photo result."

    info = BURN_INSTRUCTIONS[degree]
    return {
        "degree": degree,
        "confidence": float(fused[idx]),
        "dT": float(dT),
        "temp_warning": warning,
        "actions": info["actions"],
        "do_not": info["do_not"],
        "emergency": degree == "3rd degree",
        "hospital": HOSPITAL,
    }


# ======================= SERVER =======================
app = Flask(__name__)


@app.route("/analyze", methods=["POST"])
def analyze_route():
    try:
        t_burn = float(request.form["temp_burn"])
        t_healthy = float(request.form["temp_healthy"])
        image = Image.open(request.files["image"].stream)
    except Exception as e:
        return jsonify(error=f"bad request: {e}"), 400

    image.convert("RGB").save(f"received_{int(time.time())}.jpg")   # keep a copy
    result = analyze(image, t_burn, t_healthy)
    print("Result:", result["degree"], f"{result['confidence'] * 100:.0f}%", "dT =", round(result["dT"], 2))
    return jsonify(result)


try:                      # re-running this in a notebook stops the old server first
    _server.shutdown()
except NameError:
    pass

_server = make_server("0.0.0.0", 5000, app, threaded=True)
threading.Thread(target=_server.serve_forever, daemon=True).start()
print("Server running on port 5000. Waiting for the Raspberry Pi...")

try:
    get_ipython()         # True inside Jupyter: the server keeps running in the background
except NameError:
    while True:           # running as a normal script: keep the program alive
        time.sleep(1)
