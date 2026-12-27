"""Error analysis on the held-out test set.
Run from project root:  python -m training.analyze
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from app.engine import load

ROOT = Path(__file__).resolve().parents[1]
RENAME = {
    "tenure": "tenure_months",
    "MonthlyCharges": "monthly_charges_usd",
    "Contract": "contract",
    "InternetService": "internet_service",
    "PaymentMethod": "payment_method",
    "TechSupport": "tech_support",
    "PaperlessBilling": "paperless_billing",
}

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

model, meta = load()
df = pd.read_csv(ROOT / "data/raw/telco.csv").rename(columns=RENAME)
y = (df["Churn"] == "Yes").astype(int)
X = df[meta["features"]]

# Same split call as training, so this is the untouched test set.
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

prob = model.predict_proba(X_test)[:, 1]
pred = (prob >= meta["threshold"]).astype(int)

test = X_test.copy()
test["actual"] = y_test.values
test["prob"] = prob.round(3)
test["pred"] = pred
test["wrong"] = test["actual"] != test["pred"]

tn, fp, fn, tp = confusion_matrix(test["actual"], test["pred"]).ravel()
print(f"Test customers: {len(test)}   threshold: {meta['threshold']:.3f}")
print(f"Caught churners (TP): {tp}   Missed churners (FN): {fn}")
print(f"Correct stayers (TN): {tn}   False alarms (FP): {fp}")
print(f"Precision: {tp / (tp + fp):.2f}   Recall: {tp / (tp + fn):.2f}")

for col in ["contract", "internet_service", "payment_method", "tech_support"]:
    print(f"\n--- By {col} ---")
    g = test.groupby(col).agg(
        customers=("wrong", "size"),
        actual_churn_rate=("actual", "mean"),
        predicted_churn_rate=("pred", "mean"),
        error_rate=("wrong", "mean"),
    )
    print(g.round(2))

test["confidence_error"] = (test["prob"] - test["actual"]).abs()
worst = test[test["wrong"]].sort_values("confidence_error", ascending=False).head(8)
print("\n--- 8 most confident wrong predictions ---")
print(worst.drop(columns=["wrong", "confidence_error"]).to_string())