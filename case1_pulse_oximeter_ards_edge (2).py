"""
23CIT73 - AI Edge Computing (Module V)
Case Study I: Pulse Oximeter to Detect ARDS in Edge Server
"""
import math
import time
from flask import Flask, request, jsonify
import numpy as np

app = Flask(__name__)


def estimate_pao2_ellis(spo2: float) -> float:
    """Invert Severinghaus O2-Hb dissociation curve to estimate PaO2 (mmHg)."""
    s = max(0.50, min(0.994, spo2 / 100.0))
    a = 11700.0 / ((1.0 / s) - 1.0)
    b = math.sqrt(50.0 ** 3 + a ** 2)
    return max(20.0, math.cbrt(a + b) - math.cbrt(b - a))


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))


@app.route("/edge/ards/infer", methods=["POST"])
def infer_ards():
    t0 = time.perf_counter()
    data = request.get_json(force=True)

    spo2 = float(data.get("spo2", 97.0))
    fio2 = max(0.21, min(1.0, float(data.get("fio2", 0.21))))
    rr = float(data.get("respiratory_rate", 16.0))
    pulse = float(data.get("pulse_rate", 74.0))
    history = data.get("spo2_history", [spo2, spo2])

    pao2 = estimate_pao2_ellis(spo2)
    pf_ratio = pao2 / fio2
    sf_ratio = spo2 / fio2

    # Rolling temporal slope via OLS
    x = np.arange(len(history), dtype=float)
    slope = float(np.polyfit(x, np.array(history, dtype=float), 1)[0]) if len(history) >= 2 else 0.0

    # Edge logistic classifier weights
    logit = (
        -2.65
        + 1.85 * max(0.0, (320.0 - pf_ratio) / 100.0)
        + 0.75 * max(0.0, (rr - 20.0) / 8.0)
        + 0.85 * max(0.0, (94.0 - spo2) / 5.0)
        + 0.65 * max(0.0, -slope * 1.4)
        + 0.25 * max(0.0, (pulse - 100.0) / 30.0)
    )
    prob = sigmoid(logit)

    if pf_ratio <= 100 or (sf_ratio <= 148 and spo2 < 90):
        severity = "Severe ARDS"
    elif pf_ratio <= 200 or (sf_ratio <= 235 and spo2 < 92):
        severity = "Moderate ARDS"
    elif pf_ratio <= 300 or (spo2 < 93 and rr >= 22):
        severity = "Mild ARDS"
    else:
        severity = "Normal"

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return jsonify({
        "estimated_pao2_mmhg": round(pao2, 1),
        "pf_ratio": round(pf_ratio, 1),
        "sf_ratio": round(sf_ratio, 1),
        "ards_probability": round(prob, 3),
        "classification": severity,
        "edge_latency_ms": latency_ms,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)
