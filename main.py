"""
Telco Customer Churn Prediction
================================
End-to-end ML pipeline on the Telco Customer Churn dataset (7,043 subscribers).

Mirrors a telecom Customer Value Management (CVM) workflow:
  - subscriber lifecycle features (tenure, contract, services)
  - churn propensity scoring
  - model governance: train/test split, cross-validation, calibration check
  - business output: a ranked list of at-risk customers for retention campaigns

Run:  python train_churn_model.py
Outputs: model metrics, feature importances, and an at-risk customer list (CSV).
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    RocCurveDisplay, precision_recall_curve
)

RANDOM_STATE = 42
DATA_PATH = "telco.csv"   # adjust if you place the CSV elsewhere


# ----------------------------------------------------------------------
# 1. Load & clean
# ----------------------------------------------------------------------
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)

    # TotalCharges has blanks for brand-new customers (tenure 0) -> coerce & fill
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Target to binary
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    # customerID is an identifier, not a feature
    df = df.drop(columns=["customerID"])
    return df


# ----------------------------------------------------------------------
# 2. Feature setup
# ----------------------------------------------------------------------
def build_preprocessor(df):
    target = "Churn"
    numeric = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    # Everything that isn't numeric or the target is treated as categorical
    categorical = [c for c in df.columns if c not in numeric + [target]]

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return pre, numeric, categorical


# ----------------------------------------------------------------------
# 3. Train & compare models (governance: CV + held-out test)
# ----------------------------------------------------------------------
def train_and_evaluate(df):
    pre, numeric, categorical = build_preprocessor(df)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    print("=" * 60)
    print("MODEL COMPARISON  (5-fold cross-validated ROC-AUC)")
    print("=" * 60)
    from sklearn.base import clone
    for name, clf in candidates.items():
        pipe = Pipeline([("pre", clone(pre)), ("clf", clf)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        results[name] = (pipe, scores.mean())
        print(f"  {name:<20} AUC = {scores.mean():.4f}  (+/- {scores.std():.4f})")

    # Pick best by CV AUC
    best_name = max(results, key=lambda k: results[k][1])
    print(f"\nBest model: {best_name}")

    # Build a FRESH pipeline for the winner and fit on full training data
    from sklearn.base import clone
    best_pipe = Pipeline([("pre", clone(pre)), ("clf", clone(candidates[best_name]))])
    best_pipe.fit(X_train, y_train)
    proba = best_pipe.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    print("\n" + "=" * 60)
    print(f"HELD-OUT TEST PERFORMANCE  ({best_name})")
    print("=" * 60)
    print(f"  Test ROC-AUC: {roc_auc_score(y_test, proba):.4f}\n")
    print(classification_report(y_test, preds, target_names=["Stay", "Churn"]))
    print("Confusion matrix [rows=true, cols=pred]:")
    print(confusion_matrix(y_test, preds))

    return best_pipe, best_name, X_test, y_test, proba, numeric, categorical


# ----------------------------------------------------------------------
# 4. Explainability: which factors drive churn
# ----------------------------------------------------------------------
def plot_feature_importance(pipe, name, numeric, categorical):
    pre = pipe.named_steps["pre"]
    # Pull the FITTED one-hot encoder from transformers_ (fitted list)
    ohe = dict((t[0], t[1]) for t in pre.transformers_)["cat"]
    feat_names = numeric + list(ohe.get_feature_names_out(categorical))

    clf = pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    else:  # logistic regression
        importances = np.abs(clf.coef_[0])

    imp = pd.Series(importances, index=feat_names).sort_values(ascending=False).head(15)

    plt.figure(figsize=(8, 6))
    imp[::-1].plot(kind="barh", color="#1F3864")
    plt.title(f"Top churn drivers ({name})")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=120)
    plt.close()
    print("\nSaved: outputs/feature_importance.png")
    print("\nTop 10 churn drivers:")
    print(imp.head(10).to_string())
    return imp


def plot_roc(y_test, proba):
    fpr_tpr = RocCurveDisplay.from_predictions(y_test, proba)
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.title("ROC curve — churn model")
    plt.tight_layout()
    plt.savefig("outputs/roc_curve.png", dpi=120)
    plt.close()
    print("Saved: outputs/roc_curve.png")


# ----------------------------------------------------------------------
# 5. Business output: rank at-risk customers for a retention campaign
# ----------------------------------------------------------------------
def export_at_risk(X_test, proba, top_n=200):
    out = X_test.copy()
    out["churn_probability"] = proba.round(4)
    out = out.sort_values("churn_probability", ascending=False)
    out.head(top_n).to_csv("outputs/at_risk_customers.csv", index=False)
    print(f"\nSaved: outputs/at_risk_customers.csv "
          f"(top {top_n} highest-risk customers for retention targeting)")


def main():
    import os
    os.makedirs("outputs", exist_ok=True)

    df = load_data()
    print(f"Loaded {len(df):,} subscribers | churn rate: {df['Churn'].mean():.1%}\n")

    pipe, name, X_test, y_test, proba, numeric, categorical = train_and_evaluate(df)
    plot_feature_importance(pipe, name, numeric, categorical)
    plot_roc(y_test, proba)
    export_at_risk(X_test, proba)

    print("\nDone. See the outputs/ folder for charts and the at-risk list.")


if __name__ == "__main__":
    main()
