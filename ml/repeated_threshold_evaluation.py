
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
    roc_auc_score
)
from xgboost import XGBClassifier


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

DATA_PATH = "dataset/vanguard_cleaned.csv"
OUTPUT_PATH = "ml/models/repeated_threshold_results.csv"

CUTOFF = pd.Timestamp("2026-10-17 12:00:00")

SPLIT_SEEDS = [11, 21, 42, 52, 62]

THRESHOLDS = [
    0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70
]

MODEL_RANDOM_STATE = 42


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

all_hospitals = np.array(sorted(df["facility_id"].unique()))

print("\n========== REPEATED THRESHOLD EVALUATION ==========")
print("Eligible hospitals:", len(all_hospitals))
print("Total eligible records:", len(df))
print("Seeds:", SPLIT_SEEDS)
print("Time cutoff:", CUTOFF)


# --------------------------------------------------
# 3. PREPROCESSOR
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
# 4. MODEL
# --------------------------------------------------

def create_model():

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
# 5. METRICS
# --------------------------------------------------

def calculate_metrics(y_true, predictions, probabilities):

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, probabilities)
    }


# --------------------------------------------------
# 6. REPEATED HOSPITAL SPLITS
# --------------------------------------------------

all_results = []
selected_thresholds = []

for number, seed in enumerate(SPLIT_SEEDS, start=1):

    print("\n" + "=" * 65)
    print(f"SPLIT {number}/{len(SPLIT_SEEDS)} | SEED {seed}")
    print("=" * 65)

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(all_hospitals)

    # 70% training, 10% validation, 20% final testing
    train_end = int(len(shuffled) * 0.70)
    validation_end = int(len(shuffled) * 0.80)

    training_hospitals = set(shuffled[:train_end])
    validation_hospitals = set(shuffled[train_end:validation_end])
    testing_hospitals = set(shuffled[validation_end:])

    # Training: earlier time period only
    train_mask = (
        df["facility_id"].isin(training_hospitals)
        & (df["ts"] < CUTOFF)
        & (
            (df["ts"] + pd.Timedelta(hours=2)) < CUTOFF
        )
    )

    # Validation: separate hospitals, later time period
    validation_mask = (
        df["facility_id"].isin(validation_hospitals)
        & (df["ts"] >= CUTOFF)
    )

    # Final testing: another separate hospital group
    test_mask = (
        df["facility_id"].isin(testing_hospitals)
        & (df["ts"] >= CUTOFF)
    )

    train_df = df.loc[train_mask].copy()
    validation_df = df.loc[validation_mask].copy()
    test_df = df.loc[test_mask].copy()

    # Common records with known occupancy
    validation_df = validation_df.dropna(
        subset=["occ_pct"]
    ).copy()

    test_df = test_df.dropna(
        subset=["occ_pct"]
    ).copy()

    X_train = train_df[feature_columns]
    y_train = train_df["overload_next_2h"]

    X_validation = validation_df[feature_columns]
    y_validation = validation_df["overload_next_2h"]

    X_test = test_df[feature_columns]
    y_test = test_df["overload_next_2h"]

    print("Training hospitals:", len(training_hospitals))
    print("Validation hospitals:", len(validation_hospitals))
    print("Testing hospitals:", len(testing_hospitals))
    print("Training records:", len(train_df))
    print("Validation records:", len(validation_df))
    print("Testing records:", len(test_df))

    if min(len(train_df), len(validation_df), len(test_df)) == 0:
        print("Skipping split: an empty dataset was found.")
        continue

    if (
        y_train.nunique() < 2
        or y_validation.nunique() < 2
        or y_test.nunique() < 2
    ):
        print("Skipping split: a dataset contains only one class.")
        continue

    # --------------------------------------------------
    # 7. TRAIN XGBOOST
    # --------------------------------------------------

    print("\nTraining XGBoost...")

    model = create_model()
    model.fit(X_train, y_train)

    print("Training completed.")

    # --------------------------------------------------
    # 8. SELECT THRESHOLD ON VALIDATION DATA ONLY
    # --------------------------------------------------

    validation_probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    validation_scores = []

    for threshold in THRESHOLDS:

        predictions = (
            validation_probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_validation,
            predictions,
            zero_division=0
        )

        validation_scores.append({
            "threshold": threshold,
            "f1": score
        })

    validation_scores_df = pd.DataFrame(validation_scores)

    # Highest F1; if tied, choose the higher threshold
    best_row = validation_scores_df.sort_values(
        ["f1", "threshold"],
        ascending=[False, False]
    ).iloc[0]

    best_threshold = float(best_row["threshold"])

    selected_thresholds.append({
        "seed": seed,
        "best_threshold": best_threshold,
        "validation_f1": float(best_row["f1"])
    })

    print("Selected threshold:", best_threshold)
    print("Validation F1:", round(float(best_row["f1"]), 4))

    # --------------------------------------------------
    # 9. EVALUATE ON UNSEEN TEST HOSPITALS
    # --------------------------------------------------

    test_probabilities = model.predict_proba(X_test)[:, 1]

    # Default threshold
    default_predictions = (
        test_probabilities >= 0.50
    ).astype(int)

    # Validation-selected threshold
    tuned_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    # Current occupancy threshold baseline
    baseline_predictions = (
        test_df["occ_pct"].to_numpy() >= 100
    ).astype(int)

    approaches = [
        ("Threshold Baseline", baseline_predictions),
        ("XGBoost Default 0.50", default_predictions),
        ("XGBoost Tuned", tuned_predictions)
    ]

    for model_name, predictions in approaches:

        metrics = calculate_metrics(
            y_test,
            predictions,
            test_probabilities
        ) if model_name != "Threshold Baseline" else {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "roc_auc": np.nan
        }

        print(f"\n{model_name}")

        for metric, value in metrics.items():
            if pd.notna(value):
                print(f"{metric}: {value:.4f}")

        all_results.append({
            "seed": seed,
            "model": model_name,
            "training_hospitals": len(training_hospitals),
            "validation_hospitals": len(validation_hospitals),
            "testing_hospitals": len(testing_hospitals),
            "testing_records": len(test_df),
            "selected_threshold": best_threshold,
            **metrics
        })


# --------------------------------------------------
# 10. SAVE RESULTS
# --------------------------------------------------

if not all_results:
    raise RuntimeError("No valid experiment was completed.")

results_df = pd.DataFrame(all_results)
thresholds_df = pd.DataFrame(selected_thresholds)

os.makedirs("ml/models", exist_ok=True)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

thresholds_df.to_csv(
    "ml/models/selected_thresholds_by_seed.csv",
    index=False
)

print("\n\n========== RESULTS FOR EACH SPLIT ==========")

print(
    results_df[
        [
            "seed",
            "model",
            "testing_records",
            "selected_threshold",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc"
        ]
    ].round(4).to_string(index=False)
)

print("\n\n========== SELECTED THRESHOLDS ==========")
print(thresholds_df.round(4).to_string(index=False))

print("\n\n========== MEAN AND STANDARD DEVIATION ==========")

summary = results_df.groupby("model")[
    ["accuracy", "precision", "recall", "f1", "roc_auc"]
].agg(["mean", "std"])

print(summary.round(4).to_string())

print("\nResults saved to:", OUTPUT_PATH)
print("Selected thresholds saved to:")
print("ml/models/selected_thresholds_by_seed.csv")

print("\n========== EXPERIMENT COMPLETED ==========")
