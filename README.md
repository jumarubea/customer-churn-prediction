# Telco Customer Churn Prediction

A predictive model that scores telecom subscribers on their likelihood to churn, and
produces a ranked list of at-risk customers for retention campaigns — mirroring a
**Customer Value Management (CVM)** workflow.

## Dataset

The [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
— 7,043 subscribers, 21 features covering account tenure, contract type, services
subscribed, billing, and charges. Target: whether the customer churned.

## What this project does

1. **Cleans** the data (handles blank `TotalCharges` for new accounts, encodes the target).
2. **Engineers features** — numeric scaling + one-hot encoding inside a single
   scikit-learn `Pipeline` so the same transforms apply identically in training and scoring.
3. **Compares three models** with 5-fold cross-validation (Logistic Regression,
   Random Forest, Gradient Boosting) and selects the best by ROC-AUC.
4. **Evaluates on a held-out test set** it never saw during training/selection
   (model-governance practice).
5. **Explains** the model — ranks the factors driving churn.
6. **Delivers a business output** — `at_risk_customers.csv`, the highest-risk
   subscribers ranked by churn probability, ready to feed a retention campaign.

## Results

| Model | CV ROC-AUC |
|-------|-----------|
| Logistic Regression | 0.846 |
| Random Forest | 0.822 |
| **Gradient Boosting (selected)** | **0.848** |

Held-out test ROC-AUC: **0.843**

**Top churn drivers:** month-to-month contracts, low tenure, fiber-optic internet,
lack of online security / tech support, and electronic-check payment — all
actionable levers for retention offers.

## Run it

```bash
pip install pandas scikit-learn matplotlib seaborn
python train_churn_model.py
```

Outputs land in `outputs/`:
- `feature_importance.png` — top churn drivers
- `roc_curve.png` — model ROC curve
- `at_risk_customers.csv` — ranked retention target list

## How this maps to a telecom CVM role

| Workflow step | This project |
|---|---|
| Subscriber lifecycle features | tenure, contract, services, charges |
| Churn propensity scoring | per-customer churn probability |
| Model governance | CV + held-out test, model comparison, explainability |
| Commercial action | ranked at-risk list for campaign targeting |

## Next steps (production direction)

- Add a churn-vs-cost threshold to optimise campaign ROI rather than raw probability.
- Calibrate probabilities (e.g. isotonic) for reliable expected-value calculations.
- Track model drift and retrain on a schedule (MLOps).
- Surface scores in a Power BI / Tableau dashboard for the commercial team.
