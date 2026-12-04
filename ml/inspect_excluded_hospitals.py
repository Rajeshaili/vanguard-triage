
import pandas as pd

# The 12 excluded hospital IDs
excluded_ids = [
    12475976,
    51219160,
    51219731,
    51220051,
    51220168,
    51228039,
    51228492,
    51228500,
    51228781,
    51233583,
    51245199,
    51848752
]

# Load both datasets
raw = pd.read_csv("dataset/archive-120-urgences-horaire.csv")
cleaned = pd.read_csv("dataset/vanguard_cleaned.csv")

# Columns to inspect
check_columns = [
    "occ_pct",
    "civ_fonct",
    "civ_occ",
    "present",
    "waiting"
]

print("\n========== EXCLUDED HOSPITAL DIAGNOSTIC ==========")

for hospital_id in excluded_ids:

    print(f"\n\nHOSPITAL ID: {hospital_id}")

    raw_hospital = raw[raw["facility_id"] == hospital_id]
    clean_hospital = cleaned[cleaned["facility_id"] == hospital_id]

    print("\nRAW DATA:")

    for column in check_columns:
        if column in raw_hospital.columns:
            valid = raw_hospital[column].notna().sum()
            missing = raw_hospital[column].isna().sum()

            print(
                f"{column}: "
                f"{valid} available, {missing} missing"
            )

    if "occ_pct" in raw_hospital.columns:
        print("\nOccupancy percentage statistics:")
        print(raw_hospital["occ_pct"].describe())

    print("\nCLEANED DATA:")

    for column in check_columns:
        if column in clean_hospital.columns:
            valid = clean_hospital[column].notna().sum()
            missing = clean_hospital[column].isna().sum()

            print(
                f"{column}: "
                f"{valid} available, {missing} missing"
            )

    if "overload_next_2h" in clean_hospital.columns:
        valid_targets = clean_hospital["overload_next_2h"].notna().sum()
        print("Valid two-hour targets:", valid_targets)

    # Show any future-target-related columns
    related_columns = [
        col for col in clean_hospital.columns
        if "next" in col.lower() or "target" in col.lower()
    ]

    print("\nFuture/target-related columns:", related_columns)

    if not clean_hospital.empty:
        print("\nSample records:")
        print(clean_hospital.head(3).to_string(index=False))

print("\n========== DIAGNOSTIC COMPLETED ==========")
