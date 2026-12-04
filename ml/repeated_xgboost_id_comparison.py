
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

OUTPUT_PATH = (
    "ml/models/repeated_xgboost_id_comparison.csv"
)

SPLIT_SEEDS = [11, 21, 42, 52, 62]
MODEL_RANDOM_STATE = 42

CUTOFF = pd.Timestamp("2026-10-17 12:00:00")


# --------------------------------------------------
# 2. LOAD AND PREPARE DATA
# --------------------------------------------------

print("Loading dataset...")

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


# --------------------------------------------------
# 3. DEFINE FEATURES
# --------------------------------------------------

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

features_with_id = numeric_features + categorical_features
features_without_id = numeric_features

for column in numeric_features:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

all_hospitals = np.array(
    sorted(df["facility_id"].unique())
)

print("\n========== EXPERIMENT INFORMATION ==========")
print("Eligible hospitals:", len(all_hospitals))
print("Eligible records:", len(df))
print("Hospital split seeds:", SPLIT_SEEDS)
print("Time cutoff:", CUTOFF)


# --------------------------------------------------
# 4. PREPROCESSING
# --------------------------------------------------

def create_preprocessor(use_hospital_id):

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    transformers = [
        ("num", numeric_transformer, numeric_features)
    ]

    if use_hospital_id:

        categorical_transformer = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore")
                )
            ]
        )

        transformers.append(
            ("cat", categorical_transformer, categorical_features)
        )

    return ColumnTransformer(
        transformers=transformers
    )


# --------------------------------------------------
# 5. CREATE XGBOOST MODEL
# --------------------------------------------------

def create_xgboost(use_hospital_id):

    return Pipeline(
        steps=[
            (
                "preprocessor",
                create_preprocessor(use_hospital_id)
            ),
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
# 6. CALCULATE METRICS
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
        "roc_auc": roc_auc_score(
            y_true, probabilities
        )
    }


# --------------------------------------------------
# 7. REPEATED UNSEEN-HOSPITAL EVALUATION
# --------------------------------------------------

all_results = []

for split_number, split_seed in enumerate(
    SPLIT_SEEDS, start=1
):

    print("\n" + "=" * 65)
    print(
        f"SPLIT {split_number}/{len(SPLIT_SEEDS)} "
        f"| SEED {split_seed}"
    )
    print("=" * 65)

    # Select training and unseen testing hospitals
    rng = np.random.default_rng(split_seed)

    shuffled_hospitals = rng.permutation(all_hospitals)

    split_index = int(len(shuffled_hospitals) * 0.80)

    training_hospitals = set(
        shuffled_hospitals[:split_index]
    )

    testing_hospitals = set(
        shuffled_hospitals[split_index:]
    )

    # Training hospitals before cutoff
    train_mask = (
        df["facility_id"].isin(training_hospitals)
        & (df["ts"] < CUTOFF)
        & (
            (df["ts"] + pd.Timedelta(hours=2))
            < CUTOFF
        )
    )

    # Unseen hospitals after cutoff
    test_mask = (
        df["facility_id"].isin(testing_hospitals)
        & (df["ts"] >= CUTOFF)
    )

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    # Same test records for both models
    test_df = test_df.dropna(
        subset=["occ_pct"]
    ).copy()

    X_train_with_id = train_df[features_with_id]
    X_test_with_id = test_df[features_with_id]

    X_train_without_id = train_df[features_without_id]
    X_test_without_id = test_df[features_without_id]

    y_train = train_df["overload_next_2h"]
    y_test = test_df["overload_next_2h"]

    print("Training hospitals:", len(training_hospitals))
    print("Unseen testing hospitals:", len(testing_hospitals))
    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))

    if len(train_df) == 0 or len(test_df) == 0:
        print("Skipping empty split.")
        continue

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        print("Skipping split with only one target class.")
        continue

    # --------------------------------------------------
    # A. OCCUPANCY THRESHOLD BASELINE
    # --------------------------------------------------

    baseline_predictions = (
        test_df["occ_pct"].to_numpy() >= 100
    ).astype(int)

    baseline_metrics = {
        "accuracy": accuracy_score(
            y_test, baseline_predictions
        ),
        "precision": precision_score(
            y_test, baseline_predictions,
            zero_division=0
        ),
        "recall": recall_score(
            y_test, baseline_predictions,
            zero_division=0
        ),
        "f1": f1_score(
            y_test, baseline_predictions,
            zero_division=0
        ),
        "roc_auc": np.nan
    }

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
    # B. XGBOOST WITH HOSPITAL ID
    # --------------------------------------------------

    print("\nTraining XGBoost WITH hospital ID...")

    model_with_id = create_xgboost(
        use_hospital_id=True
    )

    model_with_id.fit(
        X_train_with_id,
        y_train
    )

    predictions_with_id = model_with_id.predict(
        X_test_with_id
    )

    probabilities_with_id = model_with_id.predict_proba(
        X_test_with_id
    )[:, 1]

    metrics_with_id = calculate_metrics(
        y_test,
        predictions_with_id,
        probabilities_with_id
    )

    print("\nXGBoost WITH hospital ID:")
    for metric, value in metrics_with_id.items():
        print(f"{metric}: {value:.4f}")

    all_results.append({
        "seed": split_seed,
        "model": "XGBoost WITH hospital ID",
        "training_hospitals": len(training_hospitals),
        "testing_hospitals": len(testing_hospitals),
        "training_records": len(train_df),
        "testing_records": len(test_df),
        **metrics_with_id
    })

    # --------------------------------------------------
    # C. XGBOOST WITHOUT HOSPITAL ID
    # --------------------------------------------------

    print("\nTraining XGBoost WITHOUT hospital ID...")

    model_without_id = create_xgboost(
        use_hospital_id=False
    )

    model_without_id.fit(
        X_train_without_id,
        y_train
    )

    predictions_without_id = model_without_id.predict(
        X_test_without_id
    )

    probabilities_without_id = model_without_id.predict_proba(
        X_test_without_id
    )[:, 1]

    metrics_without_id = calculate_metrics(
        y_test,
        predictions_without_id,
        probabilities_without_id
    )

    print("\nXGBoost WITHOUT hospital ID:")
    for metric, value in metrics_without_id.items():
        print(f"{metric}: {value:.4f}")

    all_results.append({
        "seed": split_seed,
        "model": "XGBoost WITHOUT hospital ID",
        "training_hospitals": len(training_hospitals),
        "testing_hospitals": len(testing_hospitals),
        "training_records": len(train_df),
        "testing_records": len(test_df),
        **metrics_without_id
    })


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

if not all_results:
    raise RuntimeError(
        "No valid split was evaluated."
    )

results_df = pd.DataFrame(all_results)

os.makedirs(
    os.path.dirname(OUTPUT_PATH),
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

print("\n\n========== RESULTS FOR EACH SPLIT ==========")

print(
    results_df[
        [
            "seed",
            "model",
            "testing_hospitals",
            "testing_records",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc"
        ]
    ].to_string(index=False)
)


# --------------------------------------------------
# 10. MEAN AND STANDARD DEVIATION
# --------------------------------------------------

print("\n\n========== MEAN PERFORMANCE ACROSS SPLITS ==========")

summary = results_df.groupby("model")[
    ["accuracy", "precision", "recall", "f1", "roc_auc"]
].agg(["mean", "std"])

print(summary.round(4).to_string())


print("\nResults saved to:", OUTPUT_PATH)

print("\n========== EVALUATION COMPLETED ==========")
