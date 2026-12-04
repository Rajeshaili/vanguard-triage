
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    log_loss
)
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression

from xgboost import XGBClassifier


# =========================================================
# 1. LOAD DATASET
# =========================================================

print("Loading dataset...")

df = pd.read_csv("dataset/vanguard_cleaned.csv")

df["ts"] = pd.to_datetime(df["ts"])
df["time_next_2h"] = pd.to_datetime(df["time_next_2h"])

df = df.dropna(subset=["overload_next_2h"]).copy()
df["overload_next_2h"] = df["overload_next_2h"].astype(int)

df = df.sort_values("ts").reset_index(drop=True)


# =========================================================
# 2. CREATE TIME FEATURES
# =========================================================

df["hour"] = df["ts"].dt.hour
df["day_of_week"] = df["ts"].dt.day_of_week
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)


# =========================================================
# 3. SELECT FEATURES
# =========================================================

numeric_features = [
    "civ_fonct",
    "civ_occ",
    "occ_pct",
    "p24h",
    "p48h",
    "present",
    "waiting",
    "dms_amb_min",
    "dms_civ_min",
    "hour",
    "day_of_week",
    "is_weekend"
]

categorical_features = ["facility_id"]

X = df[numeric_features + categorical_features]
y = df["overload_next_2h"]


# =========================================================
# 4. CHRONOLOGICAL TRAIN / CALIBRATION / TEST SPLIT
# =========================================================

# Preserve the original final test cutoff.
test_cutoff = df["ts"].quantile(0.80)

# Use the earlier 80% of the pre-test period for model training.
calibration_cutoff = df.loc[
    df["ts"] < test_cutoff, "ts"
].quantile(0.80)

# Model training period.
train_mask = (
    (df["ts"] < calibration_cutoff)
    & (df["time_next_2h"] < calibration_cutoff)
)

# Calibration period: later than training, earlier than final test.
calibration_mask = (
    (df["ts"] >= calibration_cutoff)
    & (df["ts"] < test_cutoff)
    & (df["time_next_2h"] < test_cutoff)
)

# Final untouched test period.
test_mask = df["ts"] >= test_cutoff

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_cal = X.loc[calibration_mask]
y_cal = y.loc[calibration_mask]

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

print("\n========== DATA SPLIT ==========")
print("Model training records:", len(X_train))
print("Calibration records:", len(X_cal))
print("Final test records:", len(X_test))
print("Calibration cutoff:", calibration_cutoff)
print("Final test cutoff:", test_cutoff)

if min(len(X_train), len(X_cal), len(X_test)) == 0:
    raise ValueError("One of the data splits is empty.")

if y_cal.nunique() < 2:
    raise ValueError("Calibration data must contain both classes.")

if y_test.nunique() < 2:
    raise ValueError("Final test data must contain both classes.")


# =========================================================
# 5. PREPROCESSING
# =========================================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])


# =========================================================
# 6. TRAIN XGBOOST MODEL
# =========================================================

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    ))
])

print("\nTraining XGBoost on the model-training period...")

model.fit(X_train, y_train)


# =========================================================
# 7. GET CALIBRATION PROBABILITIES
# =========================================================

print("\nGenerating calibration probabilities...")

cal_raw_prob = model.predict_proba(X_cal)[:, 1]

# Convert probabilities to log-odds for Platt scaling.
EPSILON = 1e-6

cal_raw_prob = np.clip(
    cal_raw_prob, EPSILON, 1 - EPSILON
)

cal_logits = np.log(
    cal_raw_prob / (1 - cal_raw_prob)
).reshape(-1, 1)


# =========================================================
# 8. FIT SIGMOID / PLATT CALIBRATOR
# =========================================================

print("Fitting sigmoid calibration...")

calibrator = LogisticRegression(
    random_state=42,
    max_iter=1000
)

calibrator.fit(cal_logits, y_cal)


# =========================================================
# 9. FINAL TEST PROBABILITIES
# =========================================================

print("\nGenerating final test probabilities...")

raw_test_prob = model.predict_proba(X_test)[:, 1]

raw_test_prob = np.clip(
    raw_test_prob, EPSILON, 1 - EPSILON
)

test_logits = np.log(
    raw_test_prob / (1 - raw_test_prob)
).reshape(-1, 1)

calibrated_test_prob = calibrator.predict_proba(
    test_logits
)[:, 1]

# Both models use the same 0.50 decision threshold.
raw_pred = (raw_test_prob >= 0.50).astype(int)
calibrated_pred = (
    calibrated_test_prob >= 0.50
).astype(int)


# =========================================================
# 10. EXPECTED CALIBRATION ERROR
# =========================================================

def calculate_ece(y_true, probabilities, bins=10):

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    bin_edges = np.linspace(0, 1, bins + 1)

    ece = 0.0

    for i in range(bins):

        if i == bins - 1:
            mask = (
                (probabilities >= bin_edges[i])
                & (probabilities <= bin_edges[i + 1])
            )
        else:
            mask = (
                (probabilities >= bin_edges[i])
                & (probabilities < bin_edges[i + 1])
            )

        if np.any(mask):

            average_confidence = probabilities[mask].mean()
            actual_frequency = y_true[mask].mean()

            ece += (
                np.sum(mask) / len(y_true)
            ) * abs(
                average_confidence - actual_frequency
            )

    return ece


# =========================================================
# 11. EVALUATION FUNCTION
# =========================================================

def evaluate_model(name, y_true, probabilities, predictions):

    results = {
        "Model": name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "Brier_Score": brier_score_loss(
            y_true, probabilities
        ),
        "Log_Loss": log_loss(
            y_true, probabilities, labels=[0, 1]
        ),
        "ECE": calculate_ece(y_true, probabilities)
    }

    return results


raw_results = evaluate_model(
    "Original XGBoost",
    y_test,
    raw_test_prob,
    raw_pred
)

calibrated_results = evaluate_model(
    "Sigmoid Calibrated XGBoost",
    y_test,
    calibrated_test_prob,
    calibrated_pred
)

results_df = pd.DataFrame([
    raw_results,
    calibrated_results
])


# =========================================================
# 12. PRINT RESULTS
# =========================================================

print("\n========== PROBABILITY CALIBRATION RESULTS ==========")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\nBrier Score: lower is better")
print("Log Loss: lower is better")
print("ECE: lower is better")
print("Accuracy / Precision / Recall / F1: higher is better")


# =========================================================
# 13. CALIBRATION CURVE
# =========================================================

fraction_raw, mean_raw = calibration_curve(
    y_test,
    raw_test_prob,
    n_bins=10,
    strategy="uniform"
)

fraction_cal, mean_cal = calibration_curve(
    y_test,
    calibrated_test_prob,
    n_bins=10,
    strategy="uniform"
)

plt.figure(figsize=(8, 6))

plt.plot(
    mean_raw,
    fraction_raw,
    marker="o",
    label="Original XGBoost"
)

plt.plot(
    mean_cal,
    fraction_cal,
    marker="s",
    label="Sigmoid Calibrated XGBoost"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Observed Overload Frequency")

plt.title("XGBoost Probability Calibration")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

Path("ml/models").mkdir(parents=True, exist_ok=True)

plt.savefig(
    "ml/models/probability_calibration_curve.png",
    dpi=300
)

plt.close()


# =========================================================
# 14. SAVE RESULTS AND CALIBRATED MODEL
# =========================================================

results_df.to_csv(
    "ml/models/probability_calibration_results.csv",
    index=False
)

# Save the model and calibrator together.
joblib.dump(
    {
        "model": model,
        "calibrator": calibrator,
        "epsilon": EPSILON,
        "calibration_method": "Platt scaling",
        "decision_threshold": 0.50
    },
    "ml/models/xgboost_calibrated_model.joblib"
)

print("\n========== FILES SAVED ==========")
print("ml/models/probability_calibration_results.csv")
print("ml/models/probability_calibration_curve.png")
print("ml/models/xgboost_calibrated_model.joblib")

print("\nCALIBRATION EXPERIMENT COMPLETED!")
