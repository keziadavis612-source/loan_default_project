# Nigeria Loan Default Prediction

A machine learning project that predicts whether a loan applicant will default
based on their demographic profile and loan history.

## Dataset

- Source: Data Science Nigeria Challenge — Zindi
- Rows: 4,376 loan records
- Target: `target` (0 = repaid, 1 = defaulted)
- Default rate: 21.78%

## How to Run

1. Clone this repository
2. Install dependencies: `pip install -r requirements.txt`
3. Train the model: `python train.py`

## Model Performance

| Model | ROC-AUC |
|---|---|
| LightGBM | 0.84 |
| XGBoost | 0.83 |
| Random Forest | 0.81 |

## Author
Kezia Davis 
