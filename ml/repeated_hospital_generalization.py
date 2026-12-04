
import os
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from xgboost import XGBClassifier


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

DATA_PATH = "dataset/vanguard_cleaned.csv"
OUTPUT_PATH = "ml/models/repeated_hospital_generalization_results.csv"

SPLIT_SEEDS = [11, 21, 42, 52, 62]
MODEL_RANDOM_STATE = 42

# Same cutoff used in the previous unseen-hospital test
CUTOFF = pd.Timestamp("2026-10-17 12:00:00")


# --------------------------------------------------
# 2. LOAD AND PREPARE DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["ts"] = pd.to_datetime(df["ts"], errors="coerce")

df["facility_id"] = df["facility_id"].astype(str)

df["overload_next_2h"] = pd.to_numeric(
    df["overload_next_2h"], errors="coerce"
)

# Keep rows with a valid prediction target
df = df.dropna(
    subset=["ts", "facility_id", "overload_next_2h"]
).copy()

df["overload_next_2h"] = df["overload_next_2h"].astype(int)

# Time-based features
df["hour"] = df["ts"].dt.hour
df["day_of_week"] = df["ts"].dt.day_of_week
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

# Features used in the previous experiments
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

# Convert numeric features safely
for column in numeric_features:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Target and timestamp references
y = df["overload_next_2h"]

all_hospitals = np.array(sorted(df["facility_id"].unique()))

print("\n========== REPEATED HOSPITAL GENERALIZATION TEST ==========")
print("Eligible hospitals:", len(all_hospitals))
print("Total eligible records:", len(df))
print("Hospital split seeds:", SPLIT_SEEDS)
print("Time cutoff:", CUTOFF)


# --------------------------------------------------
# 3. PREPROCESSING FUNCTION
# --------------------------------------------------

def create_preprocessor():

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

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )


# --------------------------------------------------
# 4. MODEL FUNCTIONS
# --------------------------------------------------

def create_random_forest():

    return Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_split=10,
                    min_samples_leaf=4,
                    class_weight="balanced",
                    random_state=MODEL_RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ]
    )


def create_xgboost():

    return Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=MODEL_RANDOM_STATE,
                    eval_metric="logloss",
                    tree_method="hist",
                    n_jobs=-1
                )
            )
        ]
    )


# --------------------------------------------------
# 5. EVALUATION FUNCTION
# --------------------------------------------------

def calculate_metrics(y_true, predictions, probabilities=None):

    results = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        )
    }

    if probabilities is not None:
        results["roc_auc"] = roc_auc_score(
            y_true, probabilities
        )
    else:
        results["roc_auc"] = np.nan

    return results


# --------------------------------------------------
# 6. REPEAT THE HOSPITAL SPLIT EXPERIMENT
# --------------------------------------------------

all_results = []

for split_number, split_seed in enumerate(SPLIT_SEEDS, start=1):

    print("\n" + "=" * 60)
    print(f"SPLIT {split_number}/{len(SPLIT_SEEDS)} | SEED {split_seed}")
    print("=" * 60)

    # Select different held-out hospitals for each seed
    rng = np.random.default_rng(split_seed)
    shuffled_hospitals = rng.permutation(all_hospitals)

    split_index = int(len(shuffled_hospitals) * 0.80)

    training_hospitals = set(shuffled_hospitals[:split_index])
    testing_hospitals = set(shuffled_hospitals[split_index:])

    # Training hospitals: only records before cutoff.
    # Exclude labels whose two-hour prediction window crosses cutoff.
    train_mask = (
        df["facility_id"].isin(training_hospitals)
        & (df["ts"] < CUTOFF)
        & ((df["ts"] + pd.Timedelta(hours=2)) < CUTOFF)
    )

    # Held-out hospitals: only records at or after cutoff.
    test_mask = (
        df["facility_id"].isin(testing_hospitals)
        & (df["ts"] >= CUTOFF)
    )

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    # Use the same test records for all three approaches.
    # The threshold baseline requires known current occupancy.
    test_df = test_df.dropna(subset=["occ_pct"]).copy()

    X_train = train_df[feature_columns]
    y_train = train_df["overload_next_2h"]

    X_test = test_df[feature_columns]
    y_test = test_df["overload_next_2h"]

    print("Training hospitals:", len(training_hospitals))
    print("Testing hospitals:", len(testing_hospitals))
    print("Training records:", len(train_df))
    print("Common testing records:", len(test_df))

    if len(train_df) == 0 or len(test_df) == 0:
        print("Skipping this split because it has no training or test records.")
        continue

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        print("Skipping this split because the target has only one class.")
        continue

    # --------------------------------------------------
    # A. CURRENT OCCUPANCY THRESHOLD BASELINE
    # --------------------------------------------------

    baseline_predictions = (
        test_df["occ_pct"].to_numpy() >= 100
    ).astype(int)

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions
    )

    print("\nOccupancy Threshold Baseline:")
    for metric, value in baseline_metrics.items():
        print(f"{metric}: {value:.4f}")

    all_results.append({
        "seed": split_seed,
        "model": "Threshold Baseline",
        "training_hospitals": len(training_hospitals),
        "testing_hospitals": len(testing_hospitals),
        "training_records": len(train_df),
        "testing_records": len(test_df),
        **baseline_metrics
    })

    # --------------------------------------------------
    # B. RANDOM FOREST
    # --------------------------------------------------

    print("\nTraining Random Forest...")

    rf_model = create_random_forest()
    rf_model.fit(X_train, y_train)

    rf_predictions = rf_model.predict(X_test)
    rf_probabilities = rf_model.predict_proba(X_test)[:, 1]

    rf_metrics = calculate_metrics(
        y_test,
        rf_predictions,
        rf_probabilities
    )

    print("Random Forest:")
    for metric, value in rf_metrics.items():
        print(f"{metric}: {value:.4f}")

    all_results.append({
        "seed": split_seed,
        "model": "Random Forest",
        "training_hospitals": len(training_hospitals),
        "testing_hospitals": len(testing_hospitals),
        "training_records": len(train_df),
        "testing_records": len(test_df),
        **rf_metrics
    })

    # --------------------------------------------------
    # C. XGBOOST
    # --------------------------------------------------

    print("\nTraining XGBoost...")

    xgb_model = create_xgboost()
    xgb_model.fit(X_train, y_train)

    xgb_predictions = xgb_model.predict(X_test)
    xgb_probabilities = xgb_model.predict_proba(X_test)[:, 1]

    xgb_metrics = calculate_metrics(
        y_test,
        xgb_predictions,
        xgb_probabilities
    )

    print("XGBoost:")
    for metric, value in xgb_metrics.items():
        print(f"{metric}: {value:.4f}")

    all_results.append({
        "seed": split_seed,
        "model": "XGBoost",
        "training_hospitals": len(training_hospitals),
        "testing_hospitals": len(testing_hospitals),
        "training_records": len(train_df),
        "testing_records": len(test_df),
        **xgb_metrics
    })


# --------------------------------------------------
# 7. SAVE AND DISPLAY RESULTS
# --------------------------------------------------

if not all_results:
    raise RuntimeError(
        "No valid split was evaluated. Check the dataset and cutoff."
    )

results_df = pd.DataFrame(all_results)

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
results_df.to_csv(OUTPUT_PATH, index=False)

print("\n\n========== RESULTS FOR EACH SPLIT ==========")
print(
    results_df[
        ["seed", "model", "testing_hospitals", "testing_records",
         "accuracy", "precision", "recall", "f1", "roc_auc"]
    ].to_string(index=False)
)

print("\n\n========== MEAN PERFORMANCE ACROSS SPLITS ==========")

summary = results_df.groupby("model")[
    ["accuracy", "precision", "recall", "f1", "roc_auc"]
].agg(["mean", "std"])

print(summary.round(4).to_string())

print("\nResults saved to:", OUTPUT_PATH)
print("\n========== EVALUATION COMPLETED ==========")
