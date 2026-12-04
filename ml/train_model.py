
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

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
    classification_report,
    confusion_matrix
)

# -----------------------------------
# 1. LOAD PREPARED DATASET
# -----------------------------------

df = pd.read_csv("dataset/vanguard_cleaned.csv")

df["ts"] = pd.to_datetime(df["ts"])
df["time_next_2h"] = pd.to_datetime(df["time_next_2h"])

df = df.dropna(subset=["overload_next_2h"]).copy()
df["overload_next_2h"] = df["overload_next_2h"].astype(int)

# -----------------------------------
# 2. CREATE TIME FEATURES
# -----------------------------------

df["hour"] = df["ts"].dt.hour
df["day_of_week"] = df["ts"].dt.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

# -----------------------------------
# 3. SELECT INPUT FEATURES
# -----------------------------------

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

X = df[feature_columns]
y = df["overload_next_2h"]

# -----------------------------------
# 4. CHRONOLOGICAL TRAIN/TEST SPLIT
# -----------------------------------

cutoff = df["ts"].quantile(0.80)

train_mask = (
    (df["ts"] < cutoff)
    & (df["time_next_2h"] < cutoff)
)

test_mask = df["ts"] >= cutoff

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

print("\n========== DATA SPLIT ==========")
print("Cutoff:", cutoff)
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Training period:",
      df.loc[train_mask, "ts"].min(),
      "to",
      df.loc[train_mask, "ts"].max())
print("Testing period:",
      df.loc[test_mask, "ts"].min(),
      "to",
      df.loc[test_mask, "ts"].max())

if len(X_train) == 0 or len(X_test) == 0:
    raise ValueError("Training or testing dataset is empty.")

# -----------------------------------
# 5. PREPROCESSING
# -----------------------------------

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

# -----------------------------------
# 6. RANDOM FOREST MODEL
# -----------------------------------

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

# -----------------------------------
# 7. MODEL PREDICTIONS
# -----------------------------------

y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

# -----------------------------------
# 8. EVALUATION
# -----------------------------------

print("\n========== RANDOM FOREST RESULTS ==========")

print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("Precision:", round(precision_score(y_test, y_pred, zero_division=0) * 100, 2), "%")

print("Recall:", round(recall_score(y_test, y_pred, zero_division=0) * 100, 2), "%")

print("F1 Score:", round(f1_score(y_test, y_pred, zero_division=0) * 100, 2), "%")

if y_test.nunique() == 2:
    print("ROC-AUC:", round(roc_auc_score(y_test, y_probability) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------------
# 9. SAVE TRAINED MODEL
# -----------------------------------

Path("ml/models").mkdir(parents=True, exist_ok=True)

joblib.dump(model, "ml/models/random_forest_model.joblib")

print("\nModel saved successfully:")
print("ml/models/random_forest_model.joblib")
