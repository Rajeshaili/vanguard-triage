# Vanguard Triage
### AI-Powered Emergency Department Triage and Hospital Capacity Prediction System

## Overview

Vanguard Triage is an AI-powered hospital operations decision-support prototype designed to analyze emergency department (ED) conditions and predict potential overcrowding risks.

The system uses historical hospital operational data and machine learning models to monitor occupancy, patient census, waiting patients, and operational trends. It provides a web-based dashboard for hospital monitoring, AI predictions, operational alerts, and historical analytics.

**Important:** This is an academic and research prototype, not a live hospital management system. It does not replace clinical triage, medical professionals, or professional medical judgment.

## Features

### 1. Hospital Dashboard
- View emergency department operational information.
- Monitor patients present and waiting.
- View occupancy percentages and operational status.
- Access historical hospital information.

### 2. Hospital Monitoring
- Monitor multiple hospital facilities.
- Select facilities using their IDs.
- View the latest available historical records.
- Analyze historical occupancy and patient trends.

### 3. AI-Based Overload Prediction
- Predict potential emergency department overload within the next two hours.
- Use a trained XGBoost classification model.
- Display overload probability and prediction results.
- Generate operational alert levels.

### 4. Operational Alert Management
- GREEN – Normal operational conditions.
- YELLOW – Warning conditions requiring attention.
- RED – High operational risk requiring urgent review.

### 5. Reports and Analytics
- Analyze historical emergency department activity.
- View occupancy and patient trends.
- Explore hospital-specific operational records.
- Review historical analytics from the available dataset.

### 6. Machine Learning and Explainability
- Random Forest and XGBoost model development and evaluation.
- Isolation Forest-based anomaly detection.
- SHAP-based feature importance and model explainability.
- Prediction evaluation and comparison with baseline methods.

### 7. System Settings and Status
- Check backend connectivity.
- Check machine learning model availability.
- Check historical dataset availability.
- View the number of supported hospital facilities.

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React.js, JavaScript, HTML, CSS |
| Build Tool | Vite |
| Charts | Recharts |
| Backend | Python, FastAPI |
| API Server | Uvicorn |
| Machine Learning | Scikit-learn, XGBoost |
| Anomaly Detection | Isolation Forest |
| Explainable AI | SHAP |
| Model Storage | Joblib |
| Data Processing | Pandas, NumPy |
| Version Control | Git, GitHub |

## Dataset

The project uses publicly available emergency department operational data from the Quebec Ministry of Health and Social Services (MSSS).

The processed dataset contains:

- 218,444 hourly records.
- 108 hospital facilities.
- Approximately 85 days of historical observations.
- Emergency department occupancy and patient census information.
- Patients waiting and other available operational indicators.

The dataset represents historical aggregate hospital operational information, not individual patient medical records.

**Data limitations:**
- The application does not receive live hospital data.
- Patient-level information is not available.
- Actual staffing levels and patient-to-doctor or patient-to-nurse ratios are not available.
- General hospital bed inventory is not available.
- Patient arrivals and departures are not directly recorded; changes in patient census are used for limited operational analysis.

Predictions and alerts should therefore be interpreted within the limitations of the available historical data.

## System Architecture

1. The React frontend provides the user interface and hospital dashboards.
2. The frontend communicates with the FastAPI backend through REST API endpoints.
3. The backend retrieves and processes historical hospital records.
4. The trained XGBoost model generates overload predictions.
5. The application displays prediction results, operational alerts, and historical analytics.

## Project Structure

```text
vanguard-triage/
│
├── backend/
│   └── main.py
│
├── dataset/
│   └── vanguard_cleaned.csv
│
├── frontend/
│   ├── src/
│   │   ├── assets/
│   │   ├── api.js
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── index.css
│   │   └── main.jsx
│   ├── package.json
│   └── ...
│
├── ml/
│   ├── models/
│   │   ├── xgboost_model.joblib
│   │   ├── random_forest_model.joblib
│   │   └── ...
│   ├── train_model.py
│   ├── train_xgboost.py
│   └── ...
│
├── .gitignore
├── package.json
├── package-lock.json
└── README.md
```

## Installation and Execution

### Prerequisites

Install the following:

- Python 3.10 or later.
- Node.js and npm.
- Git.

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd vanguard-triage
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual GitHub repository URL.

### 2. Backend Setup

Open a terminal in the project root.

Create a virtual environment:

```powershell
python -m venv backend/venv
```

Activate it:

```powershell
.\backend\venv\Scripts\Activate.ps1
```

Install the required Python packages:

```powershell
pip install fastapi uvicorn pandas numpy scikit-learn xgboost joblib shap
```

Start the backend:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

Backend API:

```text
http://127.0.0.1:8001
```

API documentation:

```text
http://127.0.0.1:8001/docs
```

### 3. Frontend Setup

Open another terminal in the project root:

```powershell
cd frontend
```

Install dependencies:

```powershell
npm install
```

Start the development server:

```powershell
npm run dev
```

Open:

```text
http://localhost:5173/
```

Keep the backend and frontend terminals running while using the application.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Project home |
| GET | `/api/health` | Backend, model, and dataset status |
| GET | `/api/hospitals` | Retrieve available hospital facilities |
| GET | `/api/hospitals/{facility_id}/latest` | Retrieve latest historical record |
| GET | `/api/hospitals/{facility_id}/history` | Retrieve historical records |
| POST | `/api/predict` | Generate overload prediction |

## Project Status

**Current Status: Working Academic Prototype**

- React frontend implemented.
- FastAPI backend implemented.
- Historical hospital dataset integrated.
- Trained machine learning models integrated.
- Multi-hospital historical monitoring implemented.
- AI-based overload prediction implemented.
- GREEN, YELLOW, and RED operational alerts implemented.
- Reports and historical analytics implemented.
- Backend API and frontend production build tested.

## Future Enhancements

- Integration with authorized real-time hospital data sources.
- Further validation using additional hospital datasets.
- Improved forecasting and generalization across unseen hospitals.
- Enhanced deployment and scalability.
- Additional operational analytics and monitoring.

## Disclaimer

Vanguard Triage is intended for academic research, software demonstration, and hospital operations analysis. Its predictions are based on historical aggregate data and should not be used as a substitute for real-time hospital information, clinical decisions, or professional medical advice.

## Author

**Project:** Vanguard Triage  
**Domain:** Information Technology, Artificial Intelligence, Healthcare Operations  
**Project Type:** Academic and Research Project