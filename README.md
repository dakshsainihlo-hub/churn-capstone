# Customer churn predictor

A small end-to-end machine learning project: train a churn model, serve it through a validated FastAPI service, try it in a Streamlit page, and run it in Docker.

> **Portfolio demo on public sample data.** The data describes a fictional telecom company (IBM sample dataset). The model is not validated for real business decisions.

**Live demo:** 
**Try the app:** https://churn-predictor-daksh.streamlit.app
**API docs:** https://churn-capstone-api.onrender.com/docs

_Free hosting: if nobody has used it for a while, the first click can take up to a minute to wake up._

## Results

Held-out test set, 1,409 customers:

| Metric | Value |
|---|---|
| ROC-AUC | 0.833 |
| PR-AUC | 0.629 (random guessing: 0.265) |
| Recall at the chosen threshold | 0.67 (catches 251 of 374 churners) |
| Precision at the chosen threshold | 0.56 (201 false alarms) |

The model is a plain logistic regression on 7 features. It ranks customers by risk reasonably well, but individual predictions are often wrong. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for the data, method and limits, and [docs/error_analysis.txt](docs/error_analysis.txt) for where it fails.

## Quick start (macOS / Linux)

Built and tested with Python 3.14.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Data and training

The trained model is included in the repository, so you can skip this and go straight to running the API. To retrain, download the raw data (it is not in the repository) and run the training script:

```bash
mkdir -p data/raw
curl -L -o data/raw/telco.csv https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
python -m training.train
```

This writes `models/model.joblib` and `models/metadata.json`. To see where the model fails on the test set: `python -m training.analyze`.

### Run the API

```bash
python -m uvicorn app.api:app --reload
```

Interactive docs: http://127.0.0.1:8000/docs

### Run the web page

In a second terminal, with the API running:

```bash
source .venv/bin/activate
python -m streamlit run ui.py
```

### Run the tests

```bash
python -m pytest -q
```

### Run with Docker

```bash
docker build -t churn-api .
docker run --rm -p 8000:8000 churn-api
```

The image runs the API only.

## API

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Churn probability and prediction for one customer |
| `GET /health` | Is the process alive |
| `GET /ready` | Is the model loaded, plus its version |

Example:

```bash
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "tenure_months": 12,
  "monthly_charges_usd": 70,
  "contract": "Month-to-month",
  "internet_service": "Fiber optic",
  "payment_method": "Electronic check",
  "tech_support": "No",
  "paperless_billing": "Yes"
}'
```

Response:

```json
{"churn_probability": 0.6717, "prediction": 1, "model_version": "churn-lr-1"}
```

Invalid input returns `422` with a list of `{field, message}` items. The submitted values are never echoed back. Bodies over 2 KB return `413`. Field values and allowed options are defined in `app/schemas.py`.

## Project layout

```
app/        API: api.py (endpoints), engine.py (model loading, prediction), schemas.py (input rules)
training/   train.py (training), analyze.py (error analysis)
tests/      test_api.py
models/     model.joblib, metadata.json (version, threshold, metrics, hashes)
data/       example_requests.csv (raw data goes in data/raw, not committed)
docs/       MODEL_CARD.md, error_analysis.txt
ui.py       Streamlit page
Dockerfile  API image
```

## Limits

- Sample data for a fictional company, one snapshot, random train/test split. Real-world performance would likely be lower.
- Probabilities are not calibrated and no fairness analysis was done.
- The request size limit checks only the `Content-Length` header. There is no authentication or rate limiting, since this is a demo.
- The model file is a joblib (pickle-based) file. Only load model files you trained yourself. The API checks the file's SHA-256 against `models/metadata.json` at startup.