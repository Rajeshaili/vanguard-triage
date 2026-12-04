
import os
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from xgboost import XGBClassifier


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

DATA_PATH = "dataset/vanguard_cleaned.csv"
CUTOFF = pd.Timestamp("2026-10-17 12:00:00")

RANDOM_STATE = 42

THRESHOLDS = [
    0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70
]


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
df["facility_id"] = df["facility_id"].astype(str)

df["overload_next_2h"] = pd.to_numeric(
    df["overload_next_2h"], errors="coerce"
)

df = df.dropna(
    subset=["ts", "facility_id", "overload_next_2h"]
).copy()

df["overload_next_2h"] = df["overload_next_2h"].astype(int)

# Time features
df["hour"] = df["ts"].dt.hour
df["day_of_week"] = df["ts"].dt.day_of_week
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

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

feature_columns = numeric_features + categorical_features

for column in numeric_features:
    df[column] = pd.to_numeric(df[column], errors="coerce")


# --------------------------------------------------
# 3. SPLIT HOSPITALS INTO THREE GROUPS
# --------------------------------------------------

all_hospitals = np.array(sorted(df["facility_id"].unique()))

rng = np.random.default_rng(RANDOM_STATE)
shuffled = rng.permutation(all_hospitals)

# Approximately 70% training, 10% validation, 20% testing
train_end = int(len(shuffled) * 0.70)
validation_end = int(len(shuffled) * 0.80)

training_hospitals = set(shuffled[:train_end])
validation_hospitals = set(shuffled[train_end:validation_end])
testing_hospitals = set(shuffled[validation_end:])

print("\n========== HOSPITAL GROUPS ==========")
print("Total hospitals:", len(all_hospitals))
print("Training hospitals:", len(training_hospitals))
print("Validation hospitals:", len(validation_hospitals))
print("Testing hospitals:", len(testing_hospitals))
print("Time cutoff:", CUTOFF)


# --------------------------------------------------
# 4. CREATE TRAINING, VALIDATION AND TEST DATA
# --------------------------------------------------

# Train only on earlier records from training hospitals.
# Exclude targets whose two-hour window crosses the cutoff.
train_mask = (
    df["facility_id"].isin(training_hospitals)
    & (df["ts"] < CUTOFF)
    & ((df["ts"] + pd.Timedelta(hours=2)) < CUTOFF)
)

# Validation uses separate hospitals in the later time period.
validation_mask = (
    df["facility_id"].isin(validation_hospitals)
    & (df["ts"] >= CUTOFF)
)

# Final test uses another separate group of hospitals.
test_mask = (
    df["facility_id"].isin(testing_hospitals)
    & (df["ts"] >= CUTOFF)
)

train_df = df.loc[train_mask].copy()
validation_df = df.loc[validation_mask].copy()
test_df = df.loc[test_mask].copy()

# Require known occupancy for fair comparison with occupancy baseline.
validation_df = validation_df.dropna(subset=["occ_pct"]).copy()
test_df = test_df.dropna(subset=["occ_pct"]).copy()

X_train = train_df[feature_columns]
y_train = train_df["overload_next_2h"]

X_validation = validation_df[feature_columns]
y_validation = validation_df["overload_next_2h"]

X_test = test_df[feature_columns]
y_test = test_df["overload_next_2h"]

print("\n========== DATASET SIZES ==========")
print("Training records:", len(train_df))
print("Validation records:", len(validation_df))
print("Final test records:", len(test_df))

if min(len(train_df), len(validation_df), len(test_df)) == 0:
    raise ValueError("One of the datasets is empty. Check the split.")

if y_train.nunique() < 2 or y_validation.nunique() < 2 or y_test.nunique() < 2:
    raise ValueError("A dataset contains only one target class.")


# --------------------------------------------------
# 5. CREATE XGBOOST PIPELINE
# --------------------------------------------------

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=-1
            )
        )
    ]
)


# --------------------------------------------------
# 6. TRAIN MODEL
# --------------------------------------------------

print("\nTraining XGBoost...")

model.fit(X_train, y_train)

print("Training completed.")


# --------------------------------------------------
# 7. TUNE THRESHOLD USING VALIDATION DATA ONLY
# --------------------------------------------------

validation_probabilities = model.predict_proba(X_validation)[:, 1]

threshold_results = []

for threshold in THRESHOLDS:

    predictions = (
        validation_probabilities >= threshold
    ).astype(int)

    threshold_results.append({
        "threshold": threshold,
        "accuracy": accuracy_score(y_validation, predictions),
        "precision": precision_score(
            y_validation, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_validation, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_validation, predictions, zero_division=0
        )
    })

threshold_df = pd.DataFrame(threshold_results)

print("\n========== VALIDATION THRESHOLD RESULTS ==========")
print(threshold_df.round(4).to_string(index=False))

# Select threshold with highest validation F1.
# In a tie, select the higher threshold.
best_row = threshold_df.sort_values(
    ["f1", "threshold"],
    ascending=[False, False]
).iloc[0]

best_threshold = float(best_row["threshold"])

print("\nSelected threshold:", best_threshold)
print("Validation F1:", round(float(best_row["f1"]), 4))


# --------------------------------------------------
# 8. EVALUATE ON FINAL UNSEEN HOSPITALS
# --------------------------------------------------

test_probabilities = model.predict_proba(X_test)[:, 1]

default_predictions = (
    test_probabilities >= 0.50
).astype(int)

tuned_predictions = (
    test_probabilities >= best_threshold
).astype(int)

baseline_predictions = (
    test_df["occ_pct"].to_numpy() >= 100
).astype(int)


def show_metrics(name, y_true, predictions, probabilities=None):

    print("\n" + name)

    print("Accuracy:",
          round(accuracy_score(y_true, predictions) * 100, 2), "%")

    print("Precision:",
          round(precision_score(
              y_true, predictions, zero_division=0
          ) * 100, 2), "%")

    print("Recall:",
          round(recall_score(
              y_true, predictions, zero_division=0
          ) * 100, 2), "%")

    print("F1 Score:",
          round(f1_score(
              y_true, predictions, zero_division=0
          ) * 100, 2), "%")

    if probabilities is not None:
        print("ROC-AUC:",
              round(roc_auc_score(y_true, probabilities) * 100, 2), "%")

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, predictions))


print("\n========== FINAL UNSEEN-HOSPITAL TEST ==========")

show_metrics(
    "Occupancy Threshold Baseline",
    y_test,
    baseline_predictions
)

show_metrics(
    "XGBoost Default Threshold (0.50)",
    y_test,
    default_predictions,
    test_probabilities
)

show_metrics(
    f"XGBoost Tuned Threshold ({best_threshold:.2f})",
    y_test,
    tuned_predictions,
    test_probabilities
)


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

os.makedirs("ml/models", exist_ok=True)

threshold_df.to_csv(
    "ml/models/validation_threshold_results.csv",
    index=False
)

print("\nValidation results saved to:")
print("ml/models/validation_threshold_results.csv")

print("\n========== THRESHOLD EVALUATION COMPLETED ==========")
