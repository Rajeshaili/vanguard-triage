
import pandas as pd
import joblib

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
    confusion_matrix
)

from xgboost import XGBClassifier


# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "vanguard_cleaned.csv"
OUTPUT_DIR = ROOT / "ml" / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

df["ts"] = pd.to_datetime(df["ts"])
df["time_next_2h"] = pd.to_datetime(df["time_next_2h"])

df = df.dropna(subset=["overload_next_2h"]).copy()
df["overload_next_2h"] = df["overload_next_2h"].astype(int)


# --------------------------------------------------
# 2. Create time features
# --------------------------------------------------

df["hour"] = df["ts"].dt.hour
df["day_of_week"] = df["ts"].dt.day_of_week
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)


# --------------------------------------------------
# 3. Define features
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

target = "overload_next_2h"

# Model A: With hospital ID
features_with_id = numeric_features + ["facility_id"]

# Model B: Without hospital ID
features_without_id = numeric_features

y = df[target]


# --------------------------------------------------
# 4. Same chronological train-test split
# --------------------------------------------------

cutoff = df["ts"].quantile(0.80)

train_mask = (
    (df["ts"] < cutoff)
    & (df["time_next_2h"] < cutoff)
)

test_mask = df["ts"] >= cutoff

print("\n========== DATA SPLIT ==========")
print("Training records:", train_mask.sum())
print("Testing records:", test_mask.sum())
print("Cutoff:", cutoff)


# --------------------------------------------------
# 5. Function to create model
# --------------------------------------------------

def create_xgboost_model(use_hospital_id):

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    transformers = [
        ("numeric", numeric_transformer, numeric_features)
    ]

    if use_hospital_id:

        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])

        transformers.append(
            ("categorical", categorical_transformer, ["facility_id"])
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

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

    return model


# --------------------------------------------------
# 6. Train and evaluate both models
# --------------------------------------------------

results = []

models = {}

experiments = [
    ("XGBoost WITH hospital ID", True),
    ("XGBoost WITHOUT hospital ID", False)
]

for model_name, use_id in experiments:

    print("\n" + "=" * 55)
    print(model_name)
    print("=" * 55)

    selected_features = (
        features_with_id if use_id else features_without_id
    )

    X_train = df.loc[train_mask, selected_features]
    y_train = y.loc[train_mask]

    X_test = df.loc[test_mask, selected_features]
    y_test = y.loc[test_mask]

    model = create_xgboost_model(use_id)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print("Training model...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )
    auc = roc_auc_score(y_test, y_probability)

    cm = confusion_matrix(y_test, y_pred)

    print("\nRESULTS")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")
    print("ROC-AUC:", round(auc * 100, 2), "%")

    print("\nConfusion Matrix:")
    print(cm)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1 Score": f1 * 100,
        "ROC-AUC": auc * 100
    })

    models[model_name] = model


# --------------------------------------------------
# 7. Compare results
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== FINAL MODEL COMPARISON ==========")
print(results_df.round(2).to_string(index=False))


# --------------------------------------------------
# 8. Save results
# --------------------------------------------------

results_path = OUTPUT_DIR / "xgboost_id_comparison.csv"

results_df.to_csv(results_path, index=False)

# Save separate model without overwriting the existing model
without_id_path = OUTPUT_DIR / "xgboost_without_hospital_id.joblib"

joblib.dump(
    models["XGBoost WITHOUT hospital ID"],
    without_id_path
)

print("\n========== FILES SAVED ==========")
print("Comparison CSV:", results_path)
print("Model without hospital ID:", without_id_path)

print("\nExisting xgboost_model.joblib was NOT modified.")
