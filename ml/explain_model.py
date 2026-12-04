
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "vanguard_cleaned.csv"
MODEL_PATH = ROOT / "ml" / "models" / "xgboost_model.joblib"
OUTPUT_DIR = ROOT / "ml" / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load dataset and trained model
# --------------------------------------------------

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

df["ts"] = pd.to_datetime(df["ts"])

print("Loading trained XGBoost model...")
pipeline = joblib.load(MODEL_PATH)

preprocessor = pipeline.named_steps["preprocessor"]
classifier = pipeline.named_steps["classifier"]

# --------------------------------------------------
# 3. Recreate the model input features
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
    "is_weekend",
]

categorical_features = ["facility_id"]

features = numeric_features + categorical_features
target = "overload_next_2h"

# Recreate time-based features
df["hour"] = df["ts"].dt.hour
df["day_of_week"] = df["ts"].dt.day_of_week
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

# Check required columns
required_columns = features + [target]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns in dataset: {missing_columns}"
    )

# --------------------------------------------------
# 4. Select the chronological test records
# --------------------------------------------------

cutoff = pd.Timestamp("2026-10-17 12:00:00")

test_df = df[
    (df["ts"] >= cutoff) &
    (df[target].notna())
].copy()

X_test = test_df[features].copy()

print("\n========== SHAP DATA ==========")
print("Test records:", len(X_test))
print("Test hospitals:", test_df["facility_id"].nunique())

if len(X_test) == 0:
    raise ValueError("No eligible test records found.")

# --------------------------------------------------
# 5. Transform features using the saved preprocessor
# --------------------------------------------------

print("\nTransforming test features...")

X_transformed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

# --------------------------------------------------
# 6. Select a sample for SHAP
# --------------------------------------------------

sample_size = min(1000, X_transformed.shape[0])

rng = np.random.default_rng(42)

sample_indices = rng.choice(
    X_transformed.shape[0],
    size=sample_size,
    replace=False
)

X_sample = X_transformed[sample_indices]

# SHAP works with a dense sample here.
if hasattr(X_sample, "toarray"):
    X_sample = X_sample.toarray()

X_sample = np.asarray(X_sample)

print("SHAP sample size:", sample_size)
print("Transformed features:", len(feature_names))

# --------------------------------------------------
# 7. Calculate SHAP values
# --------------------------------------------------

print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(classifier)

shap_values = explainer.shap_values(X_sample)

# Handle different SHAP output formats
if isinstance(shap_values, list):
    shap_values = shap_values[-1]

if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
    shap_values = shap_values[:, :, -1]

shap_values = np.asarray(shap_values)

if shap_values.ndim != 2:
    raise ValueError(
        f"Unexpected SHAP output shape: {shap_values.shape}"
    )

# --------------------------------------------------
# 8. Calculate global feature importance
# --------------------------------------------------

importance = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "mean_absolute_shap": importance
})

importance_df = importance_df.sort_values(
    by="mean_absolute_shap",
    ascending=False
)

# --------------------------------------------------
# 8A. Group hospital ID contributions
# --------------------------------------------------

facility_indices = [
    i for i, name in enumerate(feature_names)
    if str(name).startswith("categorical__facility_id_")
]

grouped_rows = []

for i, name in enumerate(feature_names):
    if i not in facility_indices:
        grouped_rows.append({
            "feature_group": str(name),
            "mean_absolute_shap": float(
                np.abs(shap_values[:, i]).mean()
            )
        })

if facility_indices:
    # Sum absolute contributions of hospital-ID columns
    # for each individual prediction, then calculate the mean.
    facility_importance = np.abs(
        shap_values[:, facility_indices]
    ).sum(axis=1).mean()

    grouped_rows.append({
        "feature_group": "Hospital identity (all hospitals)",
        "mean_absolute_shap": float(facility_importance)
    })

grouped_df = pd.DataFrame(grouped_rows).sort_values(
    by="mean_absolute_shap",
    ascending=False
)

grouped_csv = OUTPUT_DIR / "shap_grouped_importance.csv"
grouped_df.to_csv(grouped_csv, index=False)

print("\n========== GROUPED FEATURE IMPORTANCE ==========")
print(grouped_df.to_string(index=False))

# Save grouped importance chart
plt.figure(figsize=(10, 7))

plot_df = grouped_df.head(15).sort_values(
    "mean_absolute_shap"
)

plt.barh(
    plot_df["feature_group"],
    plot_df["mean_absolute_shap"]
)

plt.xlabel("Mean absolute SHAP contribution")
plt.ylabel("Feature group")
plt.title("Grouped SHAP Feature Importance")
plt.tight_layout()

grouped_plot = OUTPUT_DIR / "shap_grouped_importance.png"
plt.savefig(grouped_plot, dpi=300, bbox_inches="tight")
plt.close()

print("Grouped importance CSV:", grouped_csv)
print("Grouped importance plot:", grouped_plot)


csv_path = OUTPUT_DIR / "shap_feature_importance.csv"

importance_df.to_csv(csv_path, index=False)

print("\n========== TOP 15 FEATURES ==========")
print(importance_df.head(15).to_string(index=False))

# --------------------------------------------------
# 9. Generate SHAP summary plot
# --------------------------------------------------

print("\nGenerating SHAP summary plot...")

plt.figure()

shap.summary_plot(
    shap_values,
    X_sample,
    feature_names=feature_names,
    max_display=20,
    show=False
)

plt.tight_layout()

summary_path = OUTPUT_DIR / "shap_summary.png"

plt.savefig(
    summary_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 10. Generate SHAP feature importance plot
# --------------------------------------------------

print("Generating SHAP importance bar plot...")

plt.figure()

shap.summary_plot(
    shap_values,
    X_sample,
    feature_names=feature_names,
    plot_type="bar",
    max_display=20,
    show=False
)

plt.tight_layout()

bar_path = OUTPUT_DIR / "shap_feature_importance.png"

plt.savefig(
    bar_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 11. Final output
# --------------------------------------------------

print("\n========== SHAP ANALYSIS COMPLETED ==========")
print("Feature importance CSV:", csv_path)
print("SHAP summary plot:", summary_path)
print("SHAP bar plot:", bar_path)
