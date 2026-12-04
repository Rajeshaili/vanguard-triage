
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

df = pd.read_csv("dataset/vanguard_cleaned.csv")

df["ts"] = pd.to_datetime(df["ts"])
df["time_next_2h"] = pd.to_datetime(df["time_next_2h"])

df = df.dropna(subset=["overload_next_2h"]).copy()
df["overload_next_2h"] = df["overload_next_2h"].astype(int)

# Use the same chronological cutoff as Random Forest
cutoff = df["ts"].quantile(0.80)

test_mask = df["ts"] >= cutoff

test = df.loc[test_mask].copy()

y_true = test["overload_next_2h"]

# Baseline: predict overload if current occupancy >= 100%
y_pred = (test["occ_pct"] >= 100).astype(int)

print("\n========== PERSISTENCE BASELINE ==========")

print("Accuracy:",
      round(accuracy_score(y_true, y_pred) * 100, 2), "%")

print("Precision:",
      round(precision_score(y_true, y_pred, zero_division=0) * 100, 2), "%")

print("Recall:",
      round(recall_score(y_true, y_pred, zero_division=0) * 100, 2), "%")

print("F1 Score:",
      round(f1_score(y_true, y_pred, zero_division=0) * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nBASELINE EVALUATION COMPLETED")
