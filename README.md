# MLOps Pipeline for Credit Risk Prediction
## Operationalizing Machine Learning Models for Business Strategy Optimization

> Companion code for the academic paper:  
> **"Operationalizing Machine Learning Models for Business Strategy Optimization"**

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
