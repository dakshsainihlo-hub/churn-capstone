# Model card: customer churn classifier

## Summary
Logistic regression that estimates the probability that a telecom customer churns, using 7 account features. Built as a portfolio project to demonstrate an end-to-end workflow: training, evaluation, API, UI and Docker. **Not validated for real business decisions.**

## Data
- Source: - Source: IBM sample dataset (a fictional telecom company), 7,043 customers, about 26.5% churned. Downloaded from the IBM GitHub repository IBM/telco-customer-churn-on-icp4d (data/Telco-Customer-Churn.csv). License: no license is stated by IBM for the data file. Used here for education and portfolio purposes only.
- Target: `Churn` (Yes = 1, No = 0).
- Removed: `customerID` (an identifier) and `TotalCharges` (roughly tenure times monthly charges, so it leaks information, and it has blank values).
- The raw file is not included in this repository; download it from the source above.

## Features (7)
`tenure_months`, `monthly_charges_usd`, `contract`, `internet_service`, `payment_method`, `tech_support`, `paperless_billing`. The dataset has other columns that this model does not use.

## Training
- Random stratified split with seed 42: about 60% train, 20% validation, 20% test (1,409 customers).
- Pipeline: scaling of numeric features, one-hot encoding of categorical features, logistic regression.
- Decision threshold 0.379, chosen on the validation set to maximise F1. The test set was not used to choose the model or the threshold.

## Results (test set, 1,409 customers)
| Metric | Value |
|---|---|
| ROC-AUC | 0.833 |
| PR-AUC | 0.629 (random guessing: 0.265) |
| Precision at threshold | 0.56 |
| Recall at threshold | 0.67 |
| Accuracy | 0.77 (always predicting "stays": 0.73) |

At the threshold the model catches 251 of 374 churners, misses 123, and raises 201 false alarms.

## Error analysis
Full tables are in `docs/error_analysis.txt`.
- Roughly 85% of all mistakes are month-to-month customers. The model flags 58% of them as churners while 43% actually churn, so most errors there are false alarms. Fiber optic, electronic check and no-tech-support customers show the same over-flagging, but these groups overlap heavily, so this is probably one pattern, not four.
- The model almost never flags customers on one-year or two-year contracts (2% and 0% flagged) or customers without internet (0%), yet about 12% of one-year customers and about 8% of no-internet customers did churn. Those churners are missed.
- The 8 most confident mistakes are all churners given under 6% probability, all on long contracts with automatic payment and 45 or more months of tenure. Nothing in the seven features explains why they left.
- Some groups have only about 300 customers, so differences of a few points are noise.

## Limitations
- One dataset, one snapshot in time, and a random split instead of a time-based one, so real future performance is likely lower.
- Probabilities were not checked for calibration; treat them as scores, not true probabilities.
- No fairness analysis was done.
- The threshold maximises F1 on validation. It is not tied to the real cost of losing a customer versus making a wasted retention offer.
- The error analysis used the test set, so any model change made because of it needs a new held-out set.

## Intended use
Demonstration of a machine learning workflow only. Not for decisions about real customers.

## Reproducibility
Python 3.14, scikit-learn 1.10.0, pandas 3.1.2, numpy 2.5.5, joblib 1.6.0. Train with `python -m training.train`. Artifact hashes and training time are in `models/metadata.json`.