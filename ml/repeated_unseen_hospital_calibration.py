
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    brier_score_loss,
    log_loss
)
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression

from xgboost import XGBClassifier


# ==================================================
# 1. SETTINGS
# ==================================================

DATA_PATH = "dataset/vanguard_cleaned.csv"

OUTPUT_PATH = (
    "ml/models/repeated_unseen_hospital_calibration_results.csv"
)

SUMMARY_PATH = (
    "ml/models/repeated_unseen_hospital_calibration_summary.csv"
)

CUTOFF = pd.Timestamp("2026-10-17 12:00:00")

SPLIT_SEEDS = [11, 21, 42, 52, 62]

MODEL_RANDOM_STATE = 42

EPSILON = 1e-6

N_BINS = 10


# ==================================================
# 2. LOAD DATASET
# ==================================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

df["ts"] = pd.to_datetime(df["ts"], errors="coerce")

df["time_next_2h"] = pd.to_datetime(
    df["time_next_2h"], errors="coerce"
)

df["facility_id"] = df["facility_id"].astype(str)

df["overload_next_2h"] = pd.to_numeric(
    df["overload_next_2h"], errors="coerce"
)

df = df.dropna(
    subset=[
        "ts",
        "time_next_2h",
        "facility_id",
        "overload_next_2h"
    ]
).copy()

df["overload_next_2h"] = (
    df["overload_next_2h"].astype(int)
)

# Time features
df["hour"] = df["ts"].dt.hour

df["day_of_week"] = df["ts"].dt.day_of_week

df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)


# ==================================================
# 3. FEATURES
# ==================================================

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

feature_columns = (
    numeric_features + categorical_features
)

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


# ==================================================
# 4. PREPROCESSOR
# ==================================================

def create_preprocessor():

    numeric_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]
    )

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

    return ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_transformer,
                numeric_features
            ),
            (
                "cat",
                categorical_transformer,
                categorical_features
            )
        ]
    )


# ==================================================
# 5. XGBOOST MODEL
# ==================================================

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


# ==================================================
# 6. CALIBRATION FUNCTIONS
# ==================================================

def probability_to_logit(probabilities):

    probabilities = np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON
    )

    return np.log(
        probabilities / (1 - probabilities)
    ).reshape(-1, 1)


def calculate_ece(y_true, probabilities, bins=N_BINS):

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

            confidence = probabilities[mask].mean()

            actual_frequency = y_true[mask].mean()

            ece += (
                np.sum(mask) / len(y_true)
            ) * abs(
                confidence - actual_frequency
            )

    return ece


# ==================================================
# 7. EVALUATION FUNCTION
# ==================================================

def calculate_metrics(
    y_true,
    probabilities,
    predictions
):

    return {
        "accuracy": accuracy_score(
            y_true, predictions
        ),

        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_true,
            probabilities
        ),

        "brier_score": brier_score_loss(
            y_true,
            probabilities
        ),

        "log_loss": log_loss(
            y_true,
            probabilities,
            labels=[0, 1]
        ),

        "ece": calculate_ece(
            y_true,
            probabilities
        )
    }


# ==================================================
# 8. REPEATED HOSPITAL SPLITS
# ==================================================

all_results = []

all_curve_data = []

for number, seed in enumerate(
    SPLIT_SEEDS,
    start=1
):

    print("\n" + "=" * 65)

    print(
        f"SPLIT {number}/{len(SPLIT_SEEDS)} "
        f"| SEED {seed}"
    )

    print("=" * 65)

    rng = np.random.default_rng(seed)

    shuffled = rng.permutation(all_hospitals)

    # 70% training, 10% calibration, 20% testing
    train_end = int(len(shuffled) * 0.70)

    calibration_end = int(len(shuffled) * 0.80)

    training_hospitals = set(
        shuffled[:train_end]
    )

    calibration_hospitals = set(
        shuffled[train_end:calibration_end]
    )

    testing_hospitals = set(
        shuffled[calibration_end:]
    )

    # --------------------------------------------------
    # TRAINING DATA: BEFORE CUTOFF
    # --------------------------------------------------

    train_mask = (
        df["facility_id"].isin(training_hospitals)
        & (df["ts"] < CUTOFF)
        & (
            df["time_next_2h"]
            < CUTOFF
        )
    )

    # --------------------------------------------------
    # CALIBRATION DATA: AFTER CUTOFF
    # SEPARATE HOSPITALS
    # --------------------------------------------------

    calibration_mask = (
        df["facility_id"].isin(calibration_hospitals)
        & (df["ts"] >= CUTOFF)
    )

    # --------------------------------------------------
    # FINAL TEST DATA: AFTER CUTOFF
    # DIFFERENT UNSEEN HOSPITALS
    # --------------------------------------------------

    test_mask = (
        df["facility_id"].isin(testing_hospitals)
        & (df["ts"] >= CUTOFF)
    )

    train_df = df.loc[train_mask].copy()

    calibration_df = df.loc[
        calibration_mask
    ].copy()

    test_df = df.loc[test_mask].copy()

    # Use common records with known current occupancy.
    # This matches the previous unseen-hospital
    # evaluation protocol.

    calibration_df = calibration_df.dropna(
        subset=["occ_pct"]
    ).copy()

    test_df = test_df.dropna(
        subset=["occ_pct"]
    ).copy()

    X_train = train_df[feature_columns]

    y_train = train_df["overload_next_2h"]

    X_calibration = calibration_df[
        feature_columns
    ]

    y_calibration = calibration_df[
        "overload_next_2h"
    ]

    X_test = test_df[feature_columns]

    y_test = test_df["overload_next_2h"]

    print(
        "Training hospitals:",
        len(training_hospitals)
    )

    print(
        "Calibration hospitals:",
        len(calibration_hospitals)
    )

    print(
        "Testing hospitals:",
        len(testing_hospitals)
    )

    print("Training records:", len(train_df))

    print(
        "Calibration records:",
        len(calibration_df)
    )

    print("Testing records:", len(test_df))

    if min(
        len(train_df),
        len(calibration_df),
        len(test_df)
    ) == 0:

        print("Skipping split: empty dataset.")

        continue

    if (
        y_train.nunique() < 2
        or y_calibration.nunique() < 2
        or y_test.nunique() < 2
    ):

        print(
            "Skipping split: a dataset contains "
            "only one class."
        )

        continue

    # --------------------------------------------------
    # 9. TRAIN XGBOOST
    # --------------------------------------------------

    print("\nTraining XGBoost...")

    model = create_model()

    model.fit(X_train, y_train)

    print("XGBoost training completed.")

    # --------------------------------------------------
    # 10. FIT CALIBRATOR ON CALIBRATION HOSPITALS
    # --------------------------------------------------

    print("\nGenerating calibration probabilities...")

    calibration_probabilities = (
        model.predict_proba(X_calibration)[:, 1]
    )

    calibration_logits = probability_to_logit(
        calibration_probabilities
    )

    print("Fitting sigmoid calibrator...")

    calibrator = LogisticRegression(
        random_state=MODEL_RANDOM_STATE,
        max_iter=1000
    )

    calibrator.fit(
        calibration_logits,
        y_calibration
    )

    # --------------------------------------------------
    # 11. FINAL TEST PREDICTIONS
    # --------------------------------------------------

    print("\nEvaluating unseen testing hospitals...")

    raw_probabilities = (
        model.predict_proba(X_test)[:, 1]
    )

    raw_logits = probability_to_logit(
        raw_probabilities
    )

    calibrated_probabilities = (
        calibrator.predict_proba(raw_logits)[:, 1]
    )

    raw_predictions = (
        raw_probabilities >= 0.50
    ).astype(int)

    calibrated_predictions = (
        calibrated_probabilities >= 0.50
    ).astype(int)

    # --------------------------------------------------
    # 12. EVALUATE BOTH APPROACHES
    # --------------------------------------------------

    approaches = [
        (
            "Original XGBoost",
            raw_probabilities,
            raw_predictions
        ),

        (
            "Sigmoid Calibrated XGBoost",
            calibrated_probabilities,
            calibrated_predictions
        )
    ]

    for model_name, probabilities, predictions in approaches:

        metrics = calculate_metrics(
            y_test,
            probabilities,
            predictions
        )

        print("\n" + model_name)

        for metric, value in metrics.items():

            print(f"{metric}: {value:.5f}")

        all_results.append({
            "seed": seed,
            "model": model_name,
            "training_hospitals": len(training_hospitals),
            "calibration_hospitals": len(calibration_hospitals),
            "testing_hospitals": len(testing_hospitals),
            "testing_records": len(test_df),
            **metrics
        })

    # Keep test probabilities for pooled calibration plot.
    all_curve_data.append({
        "seed": seed,
        "y_true": y_test.to_numpy(),
        "raw_probabilities": raw_probabilities,
        "calibrated_probabilities": calibrated_probabilities
    })


# ==================================================
# 13. SAVE RESULTS
# ==================================================

if not all_results:

    raise RuntimeError(
        "No valid experiment was completed."
    )

results_df = pd.DataFrame(all_results)

os.makedirs("ml/models", exist_ok=True)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ==================================================
# 14. MEAN AND STANDARD DEVIATION
# ==================================================

metric_columns = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "brier_score",
    "log_loss",
    "ece"
]

summary = results_df.groupby("model")[
    metric_columns
].agg(["mean", "std"])

summary.to_csv(SUMMARY_PATH)


print("\n\n========== RESULTS FOR EACH SPLIT ==========")

print(
    results_df[
        [
            "seed",
            "model",
            "testing_records"
        ] + metric_columns
    ].round(5).to_string(index=False)
)


print("\n\n========== MEAN PERFORMANCE ACROSS SPLITS ==========")

print(summary.round(5).to_string())


# ==================================================
# 15. POOLED CALIBRATION CURVE
# ==================================================

# Each split evaluates a different held-out hospital group.
# The pooled graph is descriptive across repeated splits.
# Some hospitals/records may appear in multiple seeds.

if all_curve_data:

    combined_y = np.concatenate([
        item["y_true"]
        for item in all_curve_data
    ])

    combined_raw = np.concatenate([
        item["raw_probabilities"]
        for item in all_curve_data
    ])

    combined_calibrated = np.concatenate([
        item["calibrated_probabilities"]
        for item in all_curve_data
    ])

    fraction_raw, mean_raw = calibration_curve(
        combined_y,
        combined_raw,
        n_bins=N_BINS,
        strategy="uniform"
    )

    fraction_cal, mean_cal = calibration_curve(
        combined_y,
        combined_calibrated,
        n_bins=N_BINS,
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

    plt.title(
        "Repeated Unseen-Hospital Probability Calibration"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "ml/models/repeated_unseen_hospital_calibration_curve.png",
        dpi=300
    )

    plt.close()


# ==================================================
# 16. FINAL OUTPUT
# ==================================================

print("\n========== FILES SAVED ==========")

print(OUTPUT_PATH)

print(SUMMARY_PATH)

print(
    "ml/models/"
    "repeated_unseen_hospital_calibration_curve.png"
)

print("\n========== EXPERIMENT COMPLETED ==========")
