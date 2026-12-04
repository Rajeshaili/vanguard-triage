
import pandas as pd

INPUT_FILE = "dataset/archive-120-urgences-horaire.csv"
OUTPUT_FILE = "dataset/vanguard_cleaned.csv"

# Load dataset
df = pd.read_csv(INPUT_FILE)
df["ts"] = pd.to_datetime(df["ts"])

# Sort records
df = df.sort_values(["facility_id", "ts"])

# Remove duplicate hospital-time records
df = df.drop_duplicates(
    subset=["facility_id", "ts"],
    keep="first"
)

# Generate future occupancy values for each hospital
grouped = df.groupby("facility_id", sort=False)

df["occupancy_next_1h"] = grouped["occ_pct"].shift(-1)
df["occupancy_next_2h"] = grouped["occ_pct"].shift(-2)

df["time_next_1h"] = grouped["ts"].shift(-1)
df["time_next_2h"] = grouped["ts"].shift(-2)

# Verify that future records are exactly one and two hours ahead
valid_next_1h = (
    df["time_next_1h"] - df["ts"]
    == pd.Timedelta(hours=1)
)

valid_next_2h = (
    df["time_next_2h"] - df["ts"]
    == pd.Timedelta(hours=2)
)

# Keep only valid two-hour prediction targets
valid_target = (
    valid_next_1h
    & valid_next_2h
    & df["occupancy_next_1h"].notna()
    & df["occupancy_next_2h"].notna()
)

# Create overload target
df["overload_next_2h"] = pd.NA

df.loc[valid_target, "overload_next_2h"] = (
    (
        (df.loc[valid_target, "occupancy_next_1h"] >= 100)
        | (df.loc[valid_target, "occupancy_next_2h"] >= 100)
    ).astype(int)
)

# Save prepared dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\n========== DATASET PREPARATION ==========")
print("Total records:", len(df))
print("Unique hospitals:", df["facility_id"].nunique())
print("Valid prediction records:", valid_target.sum())
print("Excluded records:", (~valid_target).sum())

print("\n========== TARGET DISTRIBUTION ==========")
print(df["overload_next_2h"].value_counts(dropna=False))

print("\nSaved file:", OUTPUT_FILE)
print("\nDATASET PREPARATION COMPLETED")
