
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from xgboost import XGBClassifier


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("dataset/vanguard_cleaned.csv")

df["ts"] = pd.to_datetime(df["ts"])
df["time_next_2h"] = pd.to_datetime(df["time_next_2h"])

df = df.dropna(subset=["overload_next_2h"]).copy()
df["overload_next_2h"] = df["overload_next_2h"].astype(int)

# Time features
df["hour"] = df["ts"].dt.hour
df["day_of_week"] = df["ts"].dt.day_of_week
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)


# ==========================================
# 2. FEATURES
# ==========================================

numeric_features = [
    "civ_fonct", "civ_occ", "occ_pct",
    "p24h", "p48h", "present", "waiting",
    "dms_amb_min", "dms_civ_min",
    "hour", "day_of_week", "is_weekend"
]

categorical_features = ["facility_id"]

X = df[numeric_features + categorical_features]
y = df["overload_next_2h"]


# ==========================================
# 3. UNSEEN HOSPITAL SPLIT
# ==========================================

hospital_ids = np.array(sorted(df["facility_id"].unique()))

rng = np.random.default_rng(42)
rng.shuffle(hospital_ids)

split_index = int(len(hospital_ids) * 0.80)

train_hospitals = hospital_ids[:split_index]
test_hospitals = hospital_ids[split_index:]

cutoff = df["ts"].quantile(0.80)

train_mask = (
    df["facility_id"].isin(train_hospitals)
    & (df["ts"] < cutoff)
    & (df["time_next_2h"] < cutoff)
)

test_mask = (
    df["facility_id"].isin(test_hospitals)
    & (df["ts"] >= cutoff)
)

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]


# ==========================================
# 4. COMMON TEST RECORDS
# ==========================================

# Baseline requires a known current occupancy value.
# All models will be evaluated on these same records.

known_occupancy_mask = X_test["occ_pct"].notna()

X_test_eval = X_test.loc[known_occupancy_mask]
y_test_eval = y_test.loc[known_occupancy_mask]

print("\n========== UNSEEN HOSPITAL TEST ==========")

print("Total eligible hospitals:", len(hospital_ids))
print("Training hospitals:", len(train_hospitals))
print("Testing hospitals:", len(test_hospitals))

print("Training records:", len(X_train))
print("Original testing records:", len(X_test))
print("Testing records with known occupancy:", len(X_test_eval))
print("Testing records with missing occupancy:",
      len(X_test) - len(X_test_eval))

print("Time cutoff:", cutoff)

if X_train.empty or X_test_eval.empty:
    raise ValueError("Training or testing data is empty.")

if y_test_eval.nunique() < 2:
    raise ValueError("Test data must contain both target classes.")


# ==========================================
# 5. EVALUATION FUNCTION
# ==========================================

def evaluate_model(name, y_true, predictions, probabilities=None):

    print(f"\n========== {name} RESULTS ==========")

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

    if probabilities is not None and y_true.nunique() == 2:
        print("ROC-AUC:",
              round(roc_auc_score(y_true, probabilities) * 100, 2), "%")

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, predictions))


# ==========================================
# 6. BASELINE: OCCUPANCY THRESHOLD
# ==========================================

print("\nEvaluating occupancy threshold baseline...")

baseline_predictions = (
    X_test_eval["occ_pct"] >= 100
).astype(int)

evaluate_model(
    "OCCUPANCY THRESHOLD BASELINE",
    y_test_eval,
    baseline_predictions
)


# ==========================================
# 7. PREPROCESSING
# ==========================================

def create_preprocessor():

    return ColumnTransformer([
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric_features
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        )
    ])


# ==========================================
# 8. MODELS
# ==========================================

models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    )
}


# ==========================================
# 9. TRAIN AND EVALUATE MODELS
# ==========================================

for name, classifier in models.items():

    model = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", classifier)
    ])

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test_eval)

    probabilities = model.predict_proba(X_test_eval)[:, 1]

    evaluate_model(
        name,
        y_test_eval,
        predictions,
        probabilities
    )


# ==========================================
# 10. COMPLETED
# ==========================================

print("\n==========================================")
print("UNSEEN HOSPITAL EVALUATION COMPLETED")
print("All three approaches used the same test records.")
print("==========================================")
