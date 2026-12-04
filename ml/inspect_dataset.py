
import pandas as pd

# Load the Quebec hospital dataset
file_path = "dataset/archive-120-urgences-horaire.csv"

df = pd.read_csv(file_path)

# Convert timestamp into datetime format
df["ts"] = pd.to_datetime(df["ts"])

print("\n========== DATASET OVERVIEW ==========")

print("Total records:", len(df))
print("Total columns:", len(df.columns))

print("\n========== HOSPITAL INFORMATION ==========")

print("Unique hospitals:", df["facility_id"].nunique())

print("\n========== DATE RANGE ==========")

print("Starting date:", df["ts"].min())
print("Ending date:", df["ts"].max())

print("\n========== COLUMN INFORMATION ==========")

print(df.dtypes)

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")

print(
    "Duplicate hospital-time records:",
    df.duplicated(subset=["facility_id", "ts"]).sum()
)

print("\n========== FIRST 5 RECORDS ==========")

print(df.head())

print("\n========== DATASET SUMMARY ==========")

print(df.describe())
