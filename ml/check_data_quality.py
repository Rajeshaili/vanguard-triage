
import pandas as pd

df = pd.read_csv("dataset/archive-120-urgences-horaire.csv")
df["ts"] = pd.to_datetime(df["ts"])

df = df.sort_values(["facility_id", "ts"])

print("\n========== HOURLY CONTINUITY BY HOSPITAL ==========")

results = []

for hospital, group in df.groupby("facility_id"):

    group = group.sort_values("ts")

    differences = group["ts"].diff()

    gaps = (differences > pd.Timedelta(hours=1)).sum()

    missing_hours = (
        (differences / pd.Timedelta(hours=1) - 1)
        .clip(lower=0)
        .sum()
    )

    results.append({
        "hospital_id": hospital,
        "records": len(group),
        "hourly_gaps": int(gaps),
        "missing_hours": int(missing_hours)
    })

result_df = pd.DataFrame(results)

print(result_df.to_string(index=False))

print("\n========== SUMMARY ==========")

print("Total hospitals:", len(result_df))
print("Hospitals with gaps:",
      (result_df["hourly_gaps"] > 0).sum())

print("Total hourly gaps:",
      result_df["hourly_gaps"].sum())

print("Estimated missing hours:",
      result_df["missing_hours"].sum())

print("\n========== CHECK COMPLETED ==========")
