# MLOps Pipeline for Credit Risk Prediction
## Operationalizing Machine Learning Models for Business Strategy Optimization

> Companion code for the academic paper:  
> **"Operationalizing Machine Learning Models for Business Strategy Optimization"**





# 🏦 MLOps Pipeline for Credit Risk Assessment

## Operationalizing Machine Learning Models for Business Strategy Optimization

> **Companion code for the academic paper:**  
> *"Operationalizing Machine Learning Models for Business Strategy Optimization"*  
> Ayorinde Olanipekun & Daniel Mashao — University of Johannesburg, South Africa

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![MLflow](https://img.shields.io/badge/MLflow-2.9%2B-orange)](https://mlflow.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green)](https://xgboost.readthedocs.io/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-blue)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Prerequisites](#prerequisites)
5. [Step 1 — Clone the Repository](#step-1--clone-the-repository)
6. [Step 2 — Create & Activate a Virtual Environment](#step-2--create--activate-a-virtual-environment)
7. [Step 3 — Install Requirements](#step-3--install-requirements)
8. [Step 4 — Download the Dataset](#step-4--download-the-dataset)
9. [Step 5 — Configure the Pipeline](#step-5--configure-the-pipeline)
10. [Step 6 — Start the MLflow Tracking Server](#step-6--start-the-mlflow-tracking-server)
11. [Step 7 — Run the Full MLOps Pipeline](#step-7--run-the-full-mlops-pipeline)
12. [Step 8 — Explore Experiment Results in MLflow UI](#step-8--explore-experiment-results-in-mlflow-ui)
13. [Step 9 — Start the Prediction API](#step-9--start-the-prediction-api)
14. [Step 10 — Run Drift Monitoring](#step-10--run-drift-monitoring)
15. [Step 11 — Run Unit Tests](#step-11--run-unit-tests)
16. [Step 12 — Deploy with Docker (Optional)](#step-12--deploy-with-docker-optional)
17. [Understanding the Analysis & Results](#understanding-the-analysis--results)
18. [Business KPIs Explained](#business-kpis-explained)
19. [MLOps Components Reference](#mlops-components-reference)
20. [Troubleshooting](#troubleshooting)
21. [Citation](#citation)

---

## Overview

This repository implements a **production-grade MLOps pipeline** for credit risk prediction, demonstrating how machine learning models can be operationalized to deliver measurable business value — not just experimental accuracy scores.

The framework bridges the gap between isolated model development and real-world deployment by integrating:

- **Automated data versioning** for full reproducibility
- **XGBoost + SMOTE** for class-imbalanced credit risk modelling
- **MLflow** for experiment tracking and model governance
- **Flask REST API + Docker** for real-time inference serving
- **PSI & KS-based drift monitoring** for production alerting
- **GitHub Actions CI/CD** for zero-touch automated deployment

The case study uses the **Home Credit Default Risk** dataset and evaluates outcomes in terms of both ML metrics (AUC-ROC, KS, F1) and financial business KPIs (Net Expected Profit in ZAR).

---

## Architecture

```
                    ┌─────────────────────────────────────────────┐
                    │             MLOps Closed-Loop Pipeline        │
                    └─────────────────────────────────────────────┘
                                         │
         ┌───────────────────────────────▼────────────────────────────────┐
         │                                                                  │
  ┌──────▼──────┐   ┌──────────────┐   ┌──────────────┐   ┌─────────────┐ │
  │  Data       │──▶│  Feature     │──▶│  Model       │──▶│  MLflow     │ │
  │  Ingestion  │   │  Engineering │   │  Training    │   │  Registry   │ │
  │  & Version  │   │  + SMOTE     │   │  XGBoost     │   │  (Staging → │ │
  └─────────────┘   └──────────────┘   └──────────────┘   │  Production)│ │
                                                            └──────┬──────┘ │
  ┌─────────────┐   ┌──────────────┐   ┌──────────────┐          │        │
  │  Automated  │◀──│  Drift       │◀──│  Flask REST  │◀─────────┘        │
  │  Retraining │   │  Monitoring  │   │  API + Docker│                   │
  │  (CI/CD)    │   │  PSI / KS    │   │  /predict    │                   │
  └─────────────┘   └──────────────┘   └──────────────┘                   │
         │                                                                  │
         └──────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
Credit-risk-assessment/
│
├── .github/
│   └── workflows/
│       └── ci_cd.yml               # GitHub Actions: auto test, train, deploy
│
├── configs/
│   └── config.yaml                 # All pipeline parameters (thresholds, paths, KPIs)
│
├── data/
│   └── processed/                  # Versioned processed data artefacts (auto-generated)
│
├── src/
│   ├── data_pipeline.py            # Data ingestion, schema validation, versioning
│   ├── feature_engineering.py      # Domain feature derivation & preprocessing
│   ├── train.py                    # XGBoost training + MLflow experiment logging
│   ├── evaluate.py                 # ML metrics + business KPI computation
│   ├── serve.py                    # Flask REST API for real-time predictions
│   └── monitor.py                  # PSI & KS drift detection + alerting
│
├── scripts/
│   ├── run_pipeline.sh             # Runs the full end-to-end pipeline
│   └── retrain.sh                  # Triggers automated model retraining
│
├── tests/
│   └── test_pipeline.py            # 13 automated unit tests (all components)
│
├── Dockerfile                      # Container definition for API deployment
├── requirements.txt                # Python dependencies
├── HomeCredit_columns_description.csv  # Feature descriptions reference
├── feature_importances.csv         # Model feature importance output
└── README.md
```

---

## Prerequisites

Before you begin, ensure the following are installed on your system:

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.9 or higher | [python.org](https://www.python.org/downloads/) |
| pip | latest | Comes with Python |
| Git | any | [git-scm.com](https://git-scm.com/) |
| Docker (optional) | latest | Only for containerized deployment |
| Kaggle account | — | Required to download the dataset |

> **Windows users:** All commands below use Unix-style syntax. Use **Git Bash**, **WSL2**, or **PowerShell** where noted.

---

## Step 1 — Clone the Repository

Open a terminal and run:

```bash
git clone https://github.com/AyorindeTayo/Credit-risk-assessment.git
cd Credit-risk-assessment
```

You should now be inside the project folder. Verify the structure:

```bash
ls -la
```

---

## Step 2 — Create & Activate a Virtual Environment

It is strongly recommended to use a virtual environment to isolate project dependencies from your system Python.

**On macOS / Linux:**

```bash
# Create the virtual environment (named 'venv')
python3 -m venv venv

# Activate it
source venv/bin/activate
```

**On Windows (Command Prompt):**

```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**On Windows (PowerShell):**

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

> ✅ You will know the environment is active when you see `(venv)` at the start of your terminal prompt.

To deactivate the environment at any time:

```bash
deactivate
```

---

## Step 3 — Install Requirements

With the virtual environment active, install all dependencies from `requirements.txt`:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs the following key libraries:

| Library | Version | Purpose |
|---|---|---|
| `pandas` | ≥ 2.0.0 | Data manipulation |
| `numpy` | ≥ 1.24.0 | Numerical computation |
| `scikit-learn` | ≥ 1.3.0 | ML utilities, preprocessing |
| `xgboost` | ≥ 2.0.0 | Gradient boosting classifier |
| `imbalanced-learn` | ≥ 0.11.0 | SMOTE for class imbalance |
| `mlflow` | ≥ 2.9.2 | Experiment tracking & model registry |
| `flask` | ≥ 3.0.0 | REST API for serving predictions |
| `gunicorn` | ≥ 21.2.0 | Production WSGI server for Flask |
| `matplotlib` / `seaborn` | ≥ 3.7 / 0.12 | Visualizations |
| `scipy` | ≥ 1.11.0 | Statistical tests (KS test) |
| `pyyaml` | ≥ 6.0.1 | Loading config files |
| `joblib` | ≥ 1.3.2 | Model serialization |
| `pytest` | ≥ 7.4.0 | Unit testing |

Installation takes approximately 2–5 minutes depending on your internet speed.

> **If you encounter errors** on `xgboost` or `imbalanced-learn`, try:
> ```bash
> pip install xgboost imbalanced-learn --no-cache-dir
> ```

---

## Step 4 — Download the Dataset

This project uses the publicly available **Home Credit Default Risk** dataset from Kaggle.

**Option A — Kaggle Web Download:**

1. Go to: [https://www.kaggle.com/c/home-credit-default-risk/data](https://www.kaggle.com/c/home-credit-default-risk/data)
2. Click **Download All** (you must be signed in to Kaggle)
3. Extract the archive and locate `application_train.csv`
4. Create the data directory and place the file there:

```bash
mkdir -p data/raw
cp /path/to/application_train.csv data/raw/application_train.csv
```

**Option B — Kaggle CLI (faster):**

```bash
# Install Kaggle CLI if not already installed
pip install kaggle

# Place your kaggle.json API token in ~/.kaggle/kaggle.json
# (Download from: https://www.kaggle.com/settings → API → Create New Token)

# Download the dataset directly
kaggle competitions download -c home-credit-default-risk -p data/raw/
cd data/raw && unzip home-credit-default-risk.zip
```

**Verify the file is in place:**

```bash
ls data/raw/
# Expected output: application_train.csv  (and other files)
```

> The primary file used by the pipeline is `application_train.csv` (~166MB, 307,511 rows).

---

## Step 5 — Configure the Pipeline

All pipeline settings are controlled from a single configuration file:

```bash
cat configs/config.yaml
```

Key parameters you may want to review or adjust:

```yaml
# configs/config.yaml

data:
  raw_path: data/raw/application_train.csv
  processed_path: data/processed/

model:
  n_estimators: 500
  max_depth: 6
  learning_rate: 0.05
  subsample: 0.80
  colsample_bytree: 0.80
  scale_pos_weight: 10
  threshold: 0.35          # Decision boundary: APPROVE if prob < threshold

business_kpi:
  avg_loan_amount: 500000  # ZAR — adjust for your market
  profit_margin: 0.08      # 8% revenue on performing loans
  loss_rate: 0.45          # 45% loss rate on defaulted loans

monitoring:
  psi_threshold: 0.20      # PSI > 0.20 triggers retraining alert
  ks_alpha: 0.05           # KS test significance level
```

> You can modify `avg_loan_amount`, `profit_margin`, and `loss_rate` to adapt the business KPI outputs to any lending market or currency.

---

## Step 6 — Start the MLflow Tracking Server

MLflow tracks all experiments, hyperparameters, metrics, and model artefacts. Start the server before running the pipeline:

```bash
mlflow server --host 0.0.0.0 --port 5000
```

Leave this running in a **separate terminal window** (or run it in the background with `&` on Unix).

You can then open the MLflow UI in your browser at:

```
http://localhost:5000
```

> **Note:** If port 5000 is already in use, change it to any free port (e.g. `--port 5001`) and update the tracking URI in `configs/config.yaml` accordingly.

---

## Step 7 — Run the Full MLOps Pipeline

In a new terminal (with the virtual environment activated), run the complete end-to-end pipeline:

```bash
bash scripts/run_pipeline.sh
```

This single command sequentially executes all pipeline stages:

| Stage | Script | What Happens |
|---|---|---|
| **1. Data Ingestion** | `src/data_pipeline.py` | Loads raw data, validates schema, computes version hash |
| **2. Feature Engineering** | `src/feature_engineering.py` | Derives 5 credit features, imputes missing values, encodes categoricals |
| **3. Model Training** | `src/train.py` | Applies SMOTE, trains XGBoost, logs everything to MLflow |
| **4. Evaluation** | `src/evaluate.py` | Computes AUC-ROC, KS, F1, and business KPIs |
| **5. Model Registration** | (within `train.py`) | Registers model in MLflow Registry as `CreditRiskModel` |

Alternatively, you can run each stage individually:

```bash
# Stage 1: Data pipeline
python src/data_pipeline.py

# Stage 2: Feature engineering
python src/feature_engineering.py

# Stage 3: Train the model
python src/train.py

# Stage 4: Evaluate and compute KPIs
python src/evaluate.py
```

**Expected console output (abbreviated):**

```
[INFO] Data version hash: a3f7c8d2...
[INFO] Training samples (after SMOTE): 14,000
[INFO] Model training complete.
[INFO] AUC-ROC: 0.76 | KS: 0.42 | F1: 0.52
[INFO] Net Expected Profit: ZAR 18,175,000
[INFO] Model registered: CreditRiskModel (Stage: Staging)
```

---

## Step 8 — Explore Experiment Results in MLflow UI

Once the pipeline has run, open your browser to `http://localhost:5000` to explore:

- **Experiments tab** — All training runs with hyperparameters and metrics side by side
- **Models tab** — `CreditRiskModel` registry with version history (Staging → Production → Archived)
- **Artifacts** — Serialized preprocessor, feature importances, confusion matrix plots, business KPI reports
- **Compare runs** — Select multiple runs to compare AUC, KS, and F1 visually

To promote a model version from `Staging` to `Production` via the CLI:

```bash
mlflow models set-model-alias \
  --name CreditRiskModel \
  --model-version 1 \
  --alias "Production"
```

---

## Step 9 — Start the Prediction API

The trained model is served as a **Flask REST API** that accepts loan application data and returns a risk prediction in real time.

```bash
python src/serve.py
```

The API starts on `http://localhost:8000` and exposes three endpoints:

### `GET /health`
Health check — confirms the API is running.

```bash
curl http://localhost:8000/health
```
```json
{"status": "healthy", "model": "CreditRiskModel", "version": "1"}
```

### `GET /model/info`
Returns metadata about the currently loaded model.

```bash
curl http://localhost:8000/model/info
```

### `POST /predict`
Submit a loan application for scoring.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "AMT_INCOME_TOTAL": 150000,
    "AMT_CREDIT": 500000,
    "AMT_ANNUITY": 25000,
    "DAYS_BIRTH": -12000,
    "DAYS_EMPLOYED": -2000,
    "EXT_SOURCE_1": 0.6,
    "EXT_SOURCE_2": 0.5,
    "EXT_SOURCE_3": 0.4
  }'
```

**Response:**

```json
{
  "default_probability": 0.18,
  "risk_band": "LOW",
  "decision": "APPROVE",
  "threshold": 0.35
}
```

| Field | Description |
|---|---|
| `default_probability` | Model's estimated probability of loan default (0–1) |
| `risk_band` | `LOW` (< 0.20), `MEDIUM` (0.20–0.35), or `HIGH` (> 0.35) |
| `decision` | `APPROVE` if probability < threshold, else `REJECT` |
| `threshold` | Configurable decision boundary from `config.yaml` |

> To run in production mode with Gunicorn (multi-worker):
> ```bash
> gunicorn -w 4 -b 0.0.0.0:8000 "src.serve:app"
> ```

---

## Step 10 — Run Drift Monitoring

The monitoring module checks whether production data is drifting away from the training distribution, using two statistical methods:

- **PSI (Population Stability Index):** Detects distributional shift in input features
- **KS Test (Kolmogorov-Smirnov):** Two-sample test for statistical significance

```bash
python src/monitor.py
```

**Interpreting PSI output:**

| PSI Value | Status | Action |
|---|---|---|
| < 0.10 | ✅ Stable | No action needed |
| 0.10 – 0.20 | ⚠️ Monitor closely | Investigate feature shifts |
| > 0.20 | 🚨 Retrain required | Trigger `retrain.sh` |

**Triggering automated retraining:**

```bash
bash scripts/retrain.sh
```

This re-runs the full training pipeline with fresh data and automatically registers the new model version in the MLflow Registry.

---

## Step 11 — Run Unit Tests

The project includes 13 automated unit tests covering all core components. Run them with:

```bash
pytest tests/test_pipeline.py -v
```

The tests cover:

1. Data ingestion loads correctly
2. Schema validation detects missing columns
3. Preprocessing removes all null values
4. Data hash is deterministic across runs
5. PSI returns stable value for identical distributions
6. PSI detects shift when distributions differ
7. KS test output has correct structure
8. Drift report schema is valid
9. Business KPI values are within expected ranges
10. KS statistic boundary verification
11. SMOTE increases minority class representation
12. Feature engineering derives all 5 credit features
13. Flask API `/health` endpoint returns 200

**Expected output:**

```
tests/test_pipeline.py::test_data_ingestion PASSED
tests/test_pipeline.py::test_schema_validation PASSED
...
============ 13 passed in 4.21s ============
```

---

## Step 12 — Deploy with Docker (Optional)

For portable, cloud-ready deployment, the prediction API can be containerized with Docker.

**Build the Docker image:**

```bash
docker build -t credit-risk-api:latest .
```

**Run the container:**

```bash
docker run -d \
  -p 8000:8000 \
  --name credit-risk-api \
  credit-risk-api:latest
```

**Test the containerized API:**

```bash
curl http://localhost:8000/health
```

**Stop and remove the container:**

```bash
docker stop credit-risk-api
docker rm credit-risk-api
```

The container is compatible with cloud deployment on **AWS ECS**, **Google Cloud Run**, or **Azure Container Instances** without modification.

---

## Understanding the Analysis & Results

### ML Performance Metrics

The model is evaluated on a held-out test set (20% of data, stratified). Key metrics:

| Metric | What It Measures | Target (Real Data) |
|---|---|---|
| **AUC-ROC** | Discrimination across all thresholds | 0.74 – 0.78 |
| **KS Statistic** | Max separation between default/non-default score distributions | ≥ 0.35 |
| **F1-Score** | Balance of precision and recall at operating threshold | — |
| **Precision** | Of predicted defaults, how many were actual defaults | — |
| **Recall** | Of actual defaults, how many did the model catch | Maximize |

> **Why AUC matters for credit risk:** A 6% AUC improvement over a logistic regression baseline corresponds to approximately 12–18% more defaults correctly identified, translating to ZAR 3–5 million in additional avoided losses per 2,000 loan applications.

### The Feature Engineering Pipeline

Five domain-informed features are derived from raw applicant data:

| Feature | Formula | Business Meaning |
|---|---|---|
| `AGE_YEARS` | `DAYS_BIRTH / -365` | Applicant age in years |
| `EMPLOYMENT_YEARS` | `DAYS_EMPLOYED / -365` | Years in current employment |
| `CREDIT_INCOME_RATIO` | `AMT_CREDIT / AMT_INCOME_TOTAL` | Loan amount relative to income |
| `ANNUITY_INCOME_RATIO` | `AMT_ANNUITY / AMT_INCOME_TOTAL` | Monthly repayment burden |
| `EXT_SOURCE_MEAN` | `mean(EXT_SOURCE_1/2/3)` | Composite external credit score |

### SMOTE: Handling Class Imbalance

The dataset has a **7.85% default rate**, meaning only 1 in 13 applicants defaults. Without correction, the model would simply predict "no default" for everyone and achieve 92% accuracy — useless for risk management.

SMOTE (Synthetic Minority Over-Sampling Technique) generates synthetic minority-class examples, bringing the training class ratio to 50/50. Crucially, **SMOTE is applied only to the training set** — validation and test sets retain the original imbalanced distribution for unbiased evaluation.

---

## Business KPIs Explained

The pipeline computes financial outcomes directly from model predictions using configurable parameters (adjustable in `config.yaml`):

```
Net Expected Profit = Revenue from Good Loans − Incurred Default Losses + Avoided Default Losses
```

Default parameters reflect **South African consumer lending benchmarks** (University of Johannesburg context):

| Parameter | Default Value | Meaning |
|---|---|---|
| Average loan amount | ZAR 500,000 | Per-applicant loan size |
| Profit margin | 8% | Revenue on performing loans |
| Loss rate | 45% | Loss given default |

**Example KPI output on a 2,000-record test cohort:**

| KPI | Value (ZAR) |
|---|---|
| Revenue from Approved Loans | R 52,360,000 |
| Avoided Default Losses | R 11,250,000 |
| Incurred Default Losses | R 24,075,000 |
| **Net Expected Profit** | **R 18,175,000** |
| Default Detection Rate (Recall) | 31.85% |

> To adapt these figures to another market, simply update `avg_loan_amount`, `profit_margin`, and `loss_rate` in `configs/config.yaml` before running the pipeline.

---

## MLOps Components Reference

| Component | Tool | Config Key | Purpose |
|---|---|---|---|
| Data versioning | MD5 hash checksums | `data.processed_path` | Reproducibility & audit trail |
| Experiment tracking | MLflow Runs | `mlflow.tracking_uri` | Compare models across runs |
| Imbalance handling | SMOTE (imbalanced-learn) | `model.smote_ratio` | Improve minority class recall |
| Model training | XGBoost | `model.*` | High AUC on tabular credit data |
| Model registry | MLflow Model Registry | `mlflow.model_name` | Governed version promotion |
| API serving | Flask + Gunicorn | `serve.port` | Real-time lending decisions |
| CI/CD pipeline | GitHub Actions | `.github/workflows/ci_cd.yml` | Zero-touch automated deployment |
| Drift detection | PSI + KS test | `monitoring.psi_threshold` | Alert before accuracy degrades |
| Business KPI eval | Custom profit calculator | `business_kpi.*` | Translate AUC into ZAR value |

---

## Troubleshooting

**`ModuleNotFoundError` when running scripts**  
Ensure your virtual environment is activated (`source venv/bin/activate`) and that `pip install -r requirements.txt` completed without errors.

**`mlflow.exceptions.MlflowException: Could not find experiment`**  
Make sure the MLflow server is running (`mlflow server --host 0.0.0.0 --port 5000`) before executing the pipeline scripts.

**`FileNotFoundError: data/raw/application_train.csv not found`**  
The dataset must be downloaded manually from Kaggle. See [Step 4](#step-4--download-the-dataset).

**Flask API returns `503 Service Unavailable`**  
The model may not yet be promoted to `Production` stage in the MLflow Registry. Either promote it via the UI or run the full pipeline first.

**`xgboost` install fails on Apple Silicon (M1/M2)**  
```bash
pip install xgboost --no-binary xgboost
```

**Port 5000 already in use (macOS AirPlay conflict)**  
On macOS Monterey+, AirPlay uses port 5000. Use port 5001 instead:
```bash
mlflow server --host 0.0.0.0 --port 5001
```
Then update `mlflow.tracking_uri` in `configs/config.yaml` to `http://localhost:5001`.

---

## Citation

If you use this code or framework in your research, please cite the companion paper:

```bibtex
@article{olanipekun2025mlops,
  title   = {Operationalizing Machine Learning Models for Business Strategy Optimization},
  author  = {Olanipekun, Ayorinde and Mashao, Daniel},
  journal = {[Target Journal]},
  year    = {2025},
  institution = {University of Johannesburg, South Africa}
}
```

**Dataset citation:**

```bibtex
@misc{homecredit2018,
  title  = {Home Credit Default Risk},
  author = {Home Credit},
  year   = {2018},
  url    = {https://www.kaggle.com/c/home-credit-default-risk}
}
```

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

*Built with ❤️ at the University of Johannesburg — Data Science Across Disciplines Research Group*











---

## Project Structure

```
mlops_project/
├── data/                    # Data ingestion & versioning
├── src/
│   ├── data_pipeline.py     # Data ingestion & preprocessing
│   ├── feature_engineering.py
│   ├── train.py             # Model training with MLflow tracking
│   ├── evaluate.py          # Model evaluation & business KPIs
│   ├── serve.py             # Flask API for real-time inference
│   └── monitor.py           # Drift detection & monitoring
├── configs/
│   └── config.yaml          # Pipeline configuration
├── scripts/
│   ├── run_pipeline.sh      # Full pipeline execution script
│   └── retrain.sh           # Automated retraining script
├── tests/
│   └── test_pipeline.py     # Unit tests
├── Dockerfile               # Containerisation
├── requirements.txt
└── .github/workflows/
    └── ci_cd.yml            # CI/CD pipeline (GitHub Actions)
```

---

## Dataset

**Home Credit Default Risk** — Kaggle  
URL: https://www.kaggle.com/c/home-credit-default-risk/data  
*Alternatively: Give Me Some Credit — https://www.kaggle.com/competitions/GiveMeSomeCredit*

Download `application_train.csv` and place in `data/raw/`.

---

## Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/mlops-credit-risk.git
cd mlops-credit-risk

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start MLflow tracking server
mlflow server --host 0.0.0.0 --port 5000

# 4. Run the full MLOps pipeline
bash scripts/run_pipeline.sh

# 5. Start the prediction API
python src/serve.py

# 6. Monitor model in production
python src/monitor.py
```

---

## MLOps Components

| Component | Tool/Library | Purpose |
|-----------|-------------|---------|
| Experiment Tracking | MLflow | Log params, metrics, artifacts |
| Model Registry | MLflow Model Registry | Version & stage management |
| Data Versioning | Hash-based checksums | Reproducibility |
| Drift Detection | Custom PSI/KS stats | Data & concept drift |
| API Serving | Flask + Gunicorn | Real-time inference |
| Containerisation | Docker | Portable deployment |
| CI/CD | GitHub Actions | Automated testing & deployment |
| Monitoring | Custom + logging | Production performance tracking |

---

## Business KPIs Tracked

- Default Rate Reduction (%)
- Expected Profit per Portfolio
- AUC-ROC, KS Statistic, F1-Score
- Model Drift Alerts
- Inference Latency (ms)

---

## Citation

If you use this code in your research, please cite:

```
@article{mlops_credit_2025,
  title={Operationalizing Machine Learning Models for Business Strategy Optimization},
  journal={[Target Journal]},
  year={2025}
}
```
