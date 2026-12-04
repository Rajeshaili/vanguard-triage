
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "ml" / "models" / "xgboost_model.joblib"
DATASET_PATH = BASE_DIR / "dataset" / "vanguard_cleaned.csv"


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

try:
    model = joblib.load(MODEL_PATH)
    MODEL_STATUS = "Loaded successfully"

except Exception as error:
    model = None
    MODEL_STATUS = str(error)


# --------------------------------------------------
# LOAD HISTORICAL HOSPITAL DATASET
# --------------------------------------------------

REQUIRED_COLUMNS = [
    "facility_id",
    "ts",
    "civ_fonct",
    "civ_occ",
    "occ_pct",
    "p24h",
    "p48h",
    "present",
    "waiting",
    "dms_amb_min",
    "dms_civ_min"
]

try:
    dataset = pd.read_csv(DATASET_PATH)

    dataset["ts"] = pd.to_datetime(
        dataset["ts"],
        errors="coerce"
    )

    valid_dataset = dataset.dropna(
        subset=REQUIRED_COLUMNS
    ).copy()

    valid_dataset["facility_id"] = (
        valid_dataset["facility_id"].astype(int)
    )

    valid_dataset = valid_dataset.sort_values("ts")

    DATASET_STATUS = "Loaded successfully"

except Exception as error:
    valid_dataset = pd.DataFrame()
    DATASET_STATUS = str(error)


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Vanguard Triage API",
    description=(
        "AI-Powered Emergency Department Triage "
        "and Hospital Capacity Prediction System"
    ),
    version="1.2.0"
)


# --------------------------------------------------
# CONNECT REACT FRONTEND
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# HOSPITAL INPUT DATA MODEL
# --------------------------------------------------

class HospitalData(BaseModel):
    facility_id: int = Field(gt=0)

    civ_fonct: float = Field(ge=0)
    civ_occ: float = Field(ge=0)
    occ_pct: float = Field(ge=0)
    p24h: float = Field(ge=0)
    p48h: float = Field(ge=0)
    present: float = Field(ge=0)
    waiting: float = Field(ge=0)
    dms_amb_min: float = Field(ge=0)
    dms_civ_min: float = Field(ge=0)

    hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)


# --------------------------------------------------
# HOME API
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to Vanguard Triage API",
        "status": "Running"
    }


# --------------------------------------------------
# HEALTH CHECK API
# --------------------------------------------------

@app.get("/api/health")
def health_check():
    return {
        "project": "Vanguard Triage",
        "backend_status": "Online",
        "model_status": MODEL_STATUS,
        "dataset_status": DATASET_STATUS
    }


# --------------------------------------------------
# GET ALL AVAILABLE HOSPITALS
# --------------------------------------------------

@app.get("/api/hospitals")
def get_hospitals():

    if valid_dataset.empty:
        raise HTTPException(
            status_code=503,
            detail=(
                "Historical hospital dataset is unavailable: "
                + DATASET_STATUS
            )
        )

    hospital_ids = sorted(
        valid_dataset["facility_id"].unique().tolist()
    )

    return {
        "total_hospitals": len(hospital_ids),
        "hospitals": hospital_ids
    }


# --------------------------------------------------
# GET LATEST COMPLETE RECORD FOR A HOSPITAL
# --------------------------------------------------

@app.get("/api/hospitals/{facility_id}/latest")
def get_latest_hospital_record(facility_id: int):

    if facility_id <= 0:
        raise HTTPException(
            status_code=422,
            detail="Facility ID must be a positive integer"
        )

    if valid_dataset.empty:
        raise HTTPException(
            status_code=503,
            detail="Historical hospital dataset is unavailable"
        )

    hospital_data = valid_dataset[
        valid_dataset["facility_id"] == facility_id
    ]

    if hospital_data.empty:
        raise HTTPException(
            status_code=404,
            detail="No valid records found for this hospital"
        )

    latest_record = hospital_data.sort_values(
        "ts"
    ).iloc[-1]

    timestamp = latest_record["ts"]

    return {
        "facility_id": int(latest_record["facility_id"]),
        "timestamp": timestamp.isoformat(),
        "civ_fonct": float(latest_record["civ_fonct"]),
        "civ_occ": float(latest_record["civ_occ"]),
        "occ_pct": float(latest_record["occ_pct"]),
        "p24h": float(latest_record["p24h"]),
        "p48h": float(latest_record["p48h"]),
        "present": float(latest_record["present"]),
        "waiting": float(latest_record["waiting"]),
        "dms_amb_min": float(latest_record["dms_amb_min"]),
        "dms_civ_min": float(latest_record["dms_civ_min"]),
        "hour": int(timestamp.hour),
        "day_of_week": int(timestamp.dayofweek),
        "data_type": "Historical dataset record"
    }


# --------------------------------------------------
# GET HISTORICAL OCCUPANCY RECORDS FOR A HOSPITAL
# --------------------------------------------------

@app.get("/api/hospitals/{facility_id}/history")
def get_hospital_history(
    facility_id: int,
    limit: int = Query(default=168, ge=1, le=1000)
):

    if facility_id <= 0:
        raise HTTPException(
            status_code=422,
            detail="Facility ID must be a positive integer"
        )

    if valid_dataset.empty:
        raise HTTPException(
            status_code=503,
            detail="Historical hospital dataset is unavailable"
        )

    hospital_data = valid_dataset[
        valid_dataset["facility_id"] == facility_id
    ].copy()

    if hospital_data.empty:
        raise HTTPException(
            status_code=404,
            detail="No historical records found for this hospital"
        )

    hospital_data = hospital_data.sort_values(
        "ts"
    ).tail(limit)

    records = []

    for _, record in hospital_data.iterrows():

        timestamp = record["ts"]

        records.append({
            "timestamp": timestamp.isoformat(),
            "occupancy_percentage": float(record["occ_pct"]),
            "occupied_stretchers": float(record["civ_occ"]),
            "functional_capacity": float(record["civ_fonct"]),
            "patients_present": float(record["present"]),
            "patients_waiting": float(record["waiting"])
        })

    return {
        "facility_id": facility_id,
        "total_records": len(records),
        "requested_limit": limit,
        "data_type": "Historical dataset records",
        "history": records
    }


# --------------------------------------------------
# AI OVERLOAD PREDICTION API
# --------------------------------------------------

@app.post("/api/predict")
def predict_overload(data: HospitalData):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="ML model could not be loaded: " + MODEL_STATUS
        )

    try:
        features = pd.DataFrame([{
            "civ_fonct": data.civ_fonct,
            "civ_occ": data.civ_occ,
            "occ_pct": data.occ_pct,
            "p24h": data.p24h,
            "p48h": data.p48h,
            "present": data.present,
            "waiting": data.waiting,
            "dms_amb_min": data.dms_amb_min,
            "dms_civ_min": data.dms_civ_min,
            "hour": data.hour,
            "day_of_week": data.day_of_week,
            "is_weekend": int(data.day_of_week >= 5),
            "facility_id": data.facility_id
        }])

        probability = float(
            model.predict_proba(features)[0][1]
        )

        predicted_class = int(
            model.predict(features)[0]
        )

        if data.occ_pct >= 100 or probability >= 0.70:
            alert_level = "RED"

        elif (
            data.occ_pct >= 75
            or probability >= 0.35
        ):
            alert_level = "YELLOW"

        else:
            alert_level = "GREEN"

        return {
            "hospital_id": data.facility_id,
            "occupancy_percentage": data.occ_pct,
            "overload_probability": round(
                probability * 100, 2
            ),
            "predicted_class": predicted_class,
            "overload_prediction": (
                "Overload"
                if predicted_class == 1
                else "No overload"
            ),
            "alert_level": alert_level,
            "model_status": "Prediction successful",
            "data_type": (
                "Historical or user-provided operational data"
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
