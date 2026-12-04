
import pandas as pd

# Load the cleaned dataset
df = pd.read_csv("dataset/vanguard_cleaned.csv")

print("\n========== ORIGINAL DATASET ==========")

# Get all hospital IDs
original_hospitals = set(df["facility_id"].dropna().unique())

print("Total hospitals:", len(original_hospitals))
print("Total records:", len(df))

# Keep only records with valid two-hour prediction targets
valid_df = df.dropna(subset=["overload_next_2h"]).copy()

valid_hospitals = set(valid_df["facility_id"].dropna().unique())

print("\n========== VALID PREDICTION DATA ==========")

print("Hospitals with valid targets:", len(valid_hospitals))
print("Valid prediction records:", len(valid_df))

# Find hospitals without valid targets
missing_hospitals = original_hospitals - valid_hospitals

print("\n========== HOSPITALS WITHOUT VALID TARGETS ==========")

print("Number of excluded hospitals:", len(missing_hospitals))

if missing_hospitals:
    print("Excluded hospital IDs:")
    for hospital in sorted(missing_hospitals, key=str):
        print(hospital)
else:
    print("No hospitals excluded.")

# Count valid records per hospital
print("\n========== VALID RECORDS PER HOSPITAL ==========")

hospital_counts = valid_df.groupby("facility_id").size()

print(hospital_counts.describe())

# Show all hospitals and their record counts
print("\n========== HOSPITAL-WISE DETAILS ==========")

all_counts = (
    df.groupby("facility_id").size()
    .rename("total_records")
    .to_frame()
)

all_counts["valid_records"] = hospital_counts
all_counts["valid_records"] = all_counts["valid_records"].fillna(0).astype(int)

all_counts["status"] = all_counts["valid_records"].apply(
    lambda count: "INCLUDED" if count > 0 else "EXCLUDED"
)

print(all_counts.to_string())

print("\n========== HOSPITAL COVERAGE CHECK COMPLETED ==========")
