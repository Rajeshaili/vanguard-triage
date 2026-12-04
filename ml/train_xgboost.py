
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
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier

# 1. Load dataset
df = pd.read_csv("dataset/vanguard_cleaned.csv")

df["ts"] = pd.to_datetime(df["ts"])
df["time_next_2h"] = pd.to_datetime(df["time_next_2h"])

df = df.dropna(subset=["overload_next_2h"]).copy()
df["overload_next_2h"] = df["overload_next_2h"].astype(int)

# 2. Create time features
df["hour"] = df["ts"].dt.hour
df["day_of_week"] = df["ts"].dt.day_of_week
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

# 3. Select features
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

# 4. Same chronological split as Random Forest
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
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Cutoff:", cutoff)

# 5. Preprocessing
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

# 6. XGBoost model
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

print("\nTraining XGBoost model...")

model.fit(X_train, y_train)

# 7. Predictions
y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

# 8. Evaluation
print("\n========== XGBOOST RESULTS ==========")

print("Accuracy:",
      round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("Precision:",
      round(precision_score(y_test, y_pred, zero_division=0) * 100, 2), "%")

print("Recall:",
      round(recall_score(y_test, y_pred, zero_division=0) * 100, 2), "%")

print("F1 Score:",
      round(f1_score(y_test, y_pred, zero_division=0) * 100, 2), "%")

print("ROC-AUC:",
      round(roc_auc_score(y_test, y_probability) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 9. Save model
Path("ml/models").mkdir(parents=True, exist_ok=True)

joblib.dump(model, "ml/models/xgboost_model.joblib")

print("\nXGBoost model saved successfully!")
print("ml/models/xgboost_model.joblib")
