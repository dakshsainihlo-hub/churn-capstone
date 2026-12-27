# Data dictionary

## Source and target
- Data: IBM Telco Customer Churn sample dataset (a fictional telecom company), 7,043 customers. Not stored in this repository; see the README for the download command.
- Target: `Churn`. Yes is 1 (customer left), No is 0. About 26.5% of customers churned.

## Model inputs (7 fields)
These are the fields the API accepts. The names match `app/schemas.py`.

| Field | Type | Allowed values | Meaning |
|---|---|---|---|
| `tenure_months` | whole number | 0 to 120 | Months the customer has been with the company |
| `monthly_charges_usd` | number | 0 to 500 | Amount charged per month. The source does not state a currency; USD is assumed |
| `contract` | text | `Month-to-month`, `One year`, `Two year` | Contract type |
| `internet_service` | text | `DSL`, `Fiber optic`, `No` | Internet service type |
| `payment_method` | text | `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)` | How the customer pays |
| `tech_support` | text | `Yes`, `No`, `No internet service` | Has a tech support add-on |
| `paperless_billing` | text | `Yes`, `No` | Receives bills electronically |

Rules enforced by the API:
- `tech_support` must be `No internet service` exactly when `internet_service` is `No`.
- Unknown extra fields, missing fields, text where a number is expected, and NaN or infinity are rejected with a 422.

The accepted ranges are wider than the training data. The training data has tenure up to about 72 months and monthly charges of roughly 18 to 119. Predictions outside those ranges are extrapolation and should not be trusted.

## Leakage and excluded columns
- `TotalCharges` is excluded. It is roughly tenure times monthly charges, so it adds little new information, and it has blank values in the raw file.
- `customerID` is excluded because it is an identifier.
- The remaining columns in the raw file (for example gender and dependents) are not used by this model.

## Split
- Stratified random split with seed 42: about 60% train, 20% validation, 20% test (1,409 customers).
- The decision threshold (0.379) was chosen on the validation set.
- The test set was used for the final metrics and for the error analysis in `docs/error_analysis.txt`.

## Model outputs
| Field | Meaning |
|---|---|
| `churn_probability` | Score between 0 and 1. Not calibrated, so treat it as a ranking score |
| `prediction` | 1 if the score is at or above the threshold, otherwise 0 |
| `model_version` | Version string stored in `models/metadata.json` |