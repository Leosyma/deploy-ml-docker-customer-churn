# Churn Prediction — Telecommunications

Web application integrated with Machine Learning via REST API for predicting customer churn in a telecommunications company.

## Overview

The system uses a Gradient Boosting model trained on the Telco Customer Churn dataset (Kaggle/IBM) to classify customers with a high probability of cancellation, enabling preventive retention actions.

### Architecture

```text
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   ML Model  │────>│  REST API   │<────│   Web App   │
│ scikit-learn│     │   FastAPI   │     │  Streamlit  │
│ (training)  │     │ (prediction)│     │ (interface) │
└─────────────┘     └─────────────┘     └─────────────┘
     Docker              Docker              Docker

┌─────────────┐
│ Data Science│
│  Jupyter    │
│   (EDA)     │
└─────────────┘
     Docker
         └─────── Docker Compose (telecom-churn) ───────┘
```

The project follows an independent layered architecture, with each layer containerized using Docker:

1. **ML Model** (`ml-model/`) — Model training and serialization
2. **REST API** (`api/`) — FastAPI with prediction endpoints
3. **Web App** (`webapp/`) — Streamlit interface for interacting with the model
4. **Data Science** (`datascience/`) — Jupyter Notebook for EDA and modeling

---

## How to Reproduce the Project

### Step 1 — Prerequisites

Before getting started, make sure you have the following installed:

| Requirement    |    Minimum Version   | Verification             |
| -------------- | :------------------: | ------------------------ |
| Docker         |          24+         | `docker --version`       |
| Docker Compose |          v2          | `docker compose version` |
| Available RAM  |         4 GB         | —                        |
| Free ports     | 8000, 8501, and 8888 | —                        |

> **Note:** On Windows, use Docker Desktop with WSL2. On macOS, use Docker Desktop. On Linux, install Docker Engine and the Compose v2 plugin.

### Step 2 — Access the Project

Open the terminal or command prompt and navigate to the project folder:

```bash
cd project1_folder_path
```

### Step 3 — Configure Environment Variables (Optional)

For local overrides, copy `.env.example` to `.env`. The template contains these non-secret defaults:

```env
MODEL_PATH=/app/models/churn_model.joblib
API_HOST=0.0.0.0
API_PORT=8000
API_URL=http://api:8000
LOG_LEVEL=INFO
```

### Step 4 — Check the Data

The dataset `WA_Fn-UseC_-Telco-Customer-Churn.csv` must be available in `ml-model/data/raw/`. It is already included in the project.

If you need to download it again: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

### Step 5 — Start the Complete Stack

Run the command below from the project root folder. Remember to open Docker Desktop first:

```bash
docker compose up --build -d
```

On an existing installation, set `COMPOSE_PROJECT_NAME` to the project name shown by `docker compose ls` before starting the updated stack. This reuses the existing model-artifacts volume.

Docker Compose will run the four services:

1. **ml-model** — Trains the ML model and saves the serialized artifact (`churn_model.joblib`). It stops after completion.
2. **api** — Waits for the model to be trained, loads the artifact, and starts the REST API on port 8000. It runs an automatic health check.
3. **webapp** — Waits for the API to become healthy and starts the Streamlit application on port 8501.
4. **datascience** — Starts Jupyter Notebook on port 8888 for EDA and interactive modeling.

> **Estimated time for the first build:** 2–5 minutes, depending on Docker image downloads and dependency installation.

### Step 6 — Check if the Services Are Running

In another terminal, check the container status:

```bash
docker compose ps -a
```

Expected output:

```text
NAME           SERVICE       STATUS
ml-model       ml-model      exited (0)      ← Finished after training the model
api            api           running (healthy)
webapp         webapp        running (healthy)
datascience    datascience   running
```

You can also check the API health directly:

```bash
curl http://localhost:8000/api/v1/health
```

Expected response:

```json
{"status": "healthy", "timestamp": "...", "model_loaded": true}
```

### Step 7 — Access the Application

| Service          | URL                         | Description                   |
| ---------------- | --------------------------- | ----------------------------- |
| Jupyter Notebook | http://localhost:8888       | EDA and interactive modeling  |
| Web App          | http://localhost:8501       | Main user interface           |
| Swagger (API)    | http://localhost:8000/docs  | Interactive API documentation |
| ReDoc (API)      | http://localhost:8000/redoc | Alternative API documentation |

### Step 8 — Test the API from the Terminal (Optional)

Single prediction without using the web app:

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.50,
    "TotalCharges": 256.50
  }'
```

Model information:

```bash
curl http://localhost:8000/api/v1/model/info
```

### Step 9 — Run the Tests

```bash
# ML model tests
docker compose run --rm ml-model pytest tests/ -v

# API tests
docker compose run --rm api pytest tests/ -v

# Web app tests
docker compose run --rm webapp pytest tests/ -v
```

### Step 10 — Stop the Services

```bash
# Stop all services
docker compose down

# Stop and remove volumes (removes the trained model)
docker compose down -v
```

---

## Useful Commands

```bash
# Start in detached mode (background)
docker compose up --build -d

# View real-time logs
docker compose logs -f

# View logs from a specific service
docker compose logs -f api

# Rebuild a specific service
docker compose up --build api

# Manually retrain the model
docker compose run --rm ml-model python src/train.py
```

---

## API Endpoints

| Method | Endpoint                | Description                   |
| ------ | ----------------------- | ----------------------------- |
| POST   | `/api/v1/predict`       | Single churn prediction       |
| POST   | `/api/v1/predict/batch` | Batch prediction              |
| GET    | `/api/v1/health`        | Health check                  |
| GET    | `/api/v1/model/info`    | Model information and metrics |

Full API documentation: [docs/07_documentacao_da_api.md](docs/documentacao_da_api.md)

---

## Project Structure

```text
projeto-ml-churn/
├── docker-compose.yml           # Orchestration of the 4 services (telecom-churn)
├── .env.example                 # Environment variable template
├── .gitignore
├── README.md
│
├── ml-model/                    # Layer 1: Machine Learning Model
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── data/raw/                # Raw data
│   ├── notebooks/               # EDA and modeling
│   ├── src/                     # Source code (training, evaluation)
│   ├── models/                  # Serialized artifacts
│   ├── tests/                   # Unit tests
│   └── configs/                 # Model configurations
│
├── api/                         # Layer 2: REST API (FastAPI)
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app/                     # Application code
│   │   ├── main.py              # Entry point
│   │   ├── schemas.py           # Pydantic models
│   │   ├── routes/              # Endpoints
│   │   ├── services/            # Business logic
│   │   ├── middleware/          # Error handlers
│   │   └── utils/               # Logger
│   └── tests/                   # Tests
│
├── webapp/                      # Layer 3: Web Application (Streamlit)
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app.py                   # Entry point
│   ├── pages/                   # Pages (prediction, batch, dashboard)
│   ├── components/              # Shared components
│   ├── utils/                   # API client
│   └── tests/                   # Tests
│
├── datascience/                 # Layer 4: Jupyter Notebook (EDA)
│   ├── Dockerfile
│   └── requirements.txt
```

---

## Technologies

| Layer          | Technology                                |
| -------------- | ----------------------------------------- |
| ML Model       | Python 3.11+, scikit-learn, pandas, numpy |
| API            | FastAPI, Uvicorn, Pydantic v2             |
| Web App        | Streamlit, Plotly, httpx                  |
| Data Science   | Jupyter Notebook, matplotlib, seaborn     |
| Infrastructure | Docker, Docker Compose                    |
| Tests          | pytest, httpx                             |
