"""Run from project root: python -m training.train"""
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path

import joblib, numpy as np, pandas as pd, sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data/raw/telco.csv", ROOT / "models"
RENAME = {"tenure": "tenure_months", "MonthlyCharges": "monthly_charges_usd",
          "Contract": "contract", "InternetService": "internet_service",
          "PaymentMethod": "payment_method", "TechSupport": "tech_support",
          "PaperlessBilling": "paperless_billing"}
NUM = ["tenure_months", "monthly_charges_usd"]
CAT = ["contract", "internet_service", "payment_method", "tech_support", "paperless_billing"]
FEATURES = NUM + CAT

df = pd.read_csv(RAW).rename(columns=RENAME)
y = (df["Churn"] == "Yes").astype(int)
X = df[FEATURES]

# 60/20/20, stratified. Test set is touched exactly once, at the end.
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)

pre = ColumnTransformer([("num", StandardScaler(), NUM),
                         ("cat", OneHotEncoder(handle_unknown="error"), CAT)])
model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
model.fit(X_tr, y_tr)

# Pick the threshold on validation (best F1), never on test.
p_val = model.predict_proba(X_val)[:, 1]
prec, rec, thr = precision_recall_curve(y_val, p_val)
f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
threshold = float(thr[np.argmax(f1[:-1])])

p_test = model.predict_proba(X_test)[:, 1]
metrics = {
    "test_roc_auc": roc_auc_score(y_test, p_test),
    "test_pr_auc": average_precision_score(y_test, p_test),
    "baseline_pr_auc": float(y_test.mean()),  # a model that guesses scores this
}

OUT.mkdir(exist_ok=True)
joblib.dump(model, OUT / "model.joblib")
meta = {
    "version": "churn-lr-1", "features": FEATURES, "threshold": threshold,
    "trained_at": datetime.now(timezone.utc).isoformat(),
    "sklearn_version": sklearn.__version__, "metrics": metrics,
    "data_sha256": hashlib.sha256(RAW.read_bytes()).hexdigest(),
    "model_sha256": hashlib.sha256((OUT / "model.joblib").read_bytes()).hexdigest(),
}
(OUT / "metadata.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(metrics, indent=2), "\nthreshold:", threshold)