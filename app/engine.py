import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

MODELS = Path(__file__).resolve().parents[1] / "models"


@lru_cache(maxsize=1)
def load():
    meta = json.loads((MODELS / "metadata.json").read_text())
    blob = (MODELS / "model.joblib").read_bytes()
    if hashlib.sha256(blob).hexdigest() != meta["model_sha256"]:
        raise RuntimeError("model.joblib does not match metadata.json")
    return joblib.load(io.BytesIO(blob)), meta


def predict(features: dict) -> dict:
    model, meta = load()
    row = pd.DataFrame([features])[meta["features"]]
    p = float(model.predict_proba(row)[0, 1])
    return {
        "churn_probability": p,
        "prediction": int(p >= meta["threshold"]),
        "model_version": meta["version"],
    }