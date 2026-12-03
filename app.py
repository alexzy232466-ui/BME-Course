from pathlib import Path
import json

import joblib
import pandas as pd
from flask import Flask, render_template, request


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "heart_disease_model.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"

app = Flask(__name__)
model = joblib.load(MODEL_PATH)
with open(METRICS_PATH, encoding="utf-8") as handle:
    report = json.load(handle)

DEFAULTS = {
    "age": 57, "sex": 1, "cp": 4, "trestbps": 140, "chol": 241,
    "fbs": 0, "restecg": 0, "thalach": 123, "exang": 1,
    "oldpeak": 0.2, "slope": 2, "ca": 0, "thal": 7,
}


@app.route("/", methods=["GET", "POST"])
def index():
    values = DEFAULTS.copy()
    result = None
    if request.method == "POST":
        for key in values:
            raw = request.form.get(key, values[key])
            values[key] = float(raw)
        frame = pd.DataFrame([values])
        probability = float(model.predict_proba(frame)[0, 1])
        threshold = float(report["selected_threshold"])
        result = {
            "probability": probability,
            "percentage": probability * 100,
            "threshold": threshold,
            "positive": probability >= threshold,
        }
    return render_template("index.html", values=values, result=result, report=report)


@app.route("/performance")
def performance():
    return render_template("performance.html", report=report)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
