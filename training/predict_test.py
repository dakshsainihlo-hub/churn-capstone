"""Run from project root: python -m training.predict_test
Writes docs/test_predictions.csv for the held-out test set.
Keep the constants below identical to training/train.py."""
import hashlib, io, json
from pathlib import Path

import joblib, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW, MODELS = ROOT / "data/raw/telco.csv", ROOT / "models"
OUT = ROOT / "docs/test_predictions.csv"
RENAME = {"tenure": "tenure_months", "MonthlyCharges": "monthly_charges_usd",
          "Contract": "contract", "InternetService": "internet_service",
          "PaymentMethod": "payment_method", "TechSupport": "tech_support",
          "PaperlessBilling": "paperless_billing"}
NUM = ["tenure_months", "monthly_charges_usd"]
CAT = ["contract", "internet_service", "payment_method", "tech_support", "paperless_billing"]
FEATURES = NUM + CAT

meta = json.loads((MODELS / "metadata.json").read_text())
assert meta["features"] == FEATURES, "Feature list differs from training"

# Load the model only if it matches the hash recorded at training time.
blob = (MODELS / "model.joblib").read_bytes()
if hashlib.sha256(blob).hexdigest() != meta["model_sha256"]:
    raise SystemExit("model.joblib does not match metadata.json - refusing to load")
model = joblib.load(io.BytesIO(blob))

# Rebuild the exact same test split as training (same seed, same stratification).
df = pd.read_csv(RAW).rename(columns=RENAME)
y = (df["Churn"] == "Yes").astype(int)
X = df[FEATURES]
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

p = model.predict_proba(X_test)[:, 1]
pred = (p >= meta["threshold"]).astype(int)

# Safety check: must reproduce the test AUC saved during training.
auc = roc_auc_score(y_test, p)
if abs(auc - meta["metrics"]["test_roc_auc"]) > 1e-6:
    raise SystemExit(f"Test AUC {auc:.6f} differs from training {meta['metrics']['test_roc_auc']:.6f}")

out = pd.DataFrame({
    "row_id": X_test.index,
    "actual_churn": y_test.values,
    "churn_probability": p.round(4),
    "predicted_churn": pred,
}).sort_values("row_id")
out.to_csv(OUT, index=False)

tp = int(((pred == 1) & (y_test.values == 1)).sum())
fn = int(((pred == 0) & (y_test.values == 1)).sum())
tn = int(((pred == 0) & (y_test.values == 0)).sum())
fp = int(((pred == 1) & (y_test.values == 0)).sum())
print(f"Wrote {len(out)} rows to {OUT.relative_to(ROOT)}")
print(f"Test ROC-AUC {auc:.4f} matches training. TP={tp} FN={fn} TN={tn} FP={fp}")