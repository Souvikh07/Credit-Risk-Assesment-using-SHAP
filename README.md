# Credit Ledger — Explainable Credit Risk Assessment (XGBoost + SHAP)

An end-to-end machine learning web application for assessing consumer loan default risk with calibrated probability estimates and per-applicant **TreeSHAP** feature explanations.

Built with **FastAPI**, **XGBoost**, **scikit-learn**, and a responsive vanilla **HTML/CSS/JS** underwriting ledger interface.

---

## Key Features

- **Calibrated Default Probability**: Uses a 5-fold sigmoid-calibrated (`CalibratedClassifierCV`) XGBoost pipeline (`ROC-AUC: 0.9525`, `F1: 0.8397` at threshold `0.6952` on the held-out test split).
- **Per-Application TreeSHAP Explanations**: Computes exact TreeSHAP log-odds contributions across all 5 cross-validation fold estimators for every prediction, aggregated back to the 11 human-readable applicant features and visualized as a diverging impact chart.
- **Strict Input Validation**: Validates field bounds, categorical enums, and domain constraints (such as `person_emp_length <= person_age`) via Pydantic v2.
- **Single-Service Architecture**: FastAPI serves both the REST API (`/health`, `/predict`, `/docs`) and the static frontend (`/`), with configurable CORS support for split deployments.
- **Sample Risk Profiles**: Built-in one-click Low-Risk and High-Risk applicant presets for quick evaluation.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| Backend API | FastAPI `0.115.0`, Uvicorn `0.30.6`, Pydantic `2.9.2` |
| ML & Explainability | XGBoost `3.2.0` (native TreeSHAP `pred_contribs`), scikit-learn `1.6.1`, pandas `2.2.2`, joblib `1.4.2` |
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Testing | pytest, httpx (FastAPI `TestClient`) |
| Deployment | Docker, Render (`render.yaml`) |

---

## Project Structure

```text
.
├── main.py                   # FastAPI app, validation, prediction & TreeSHAP attribution
├── static/
│   ├── index.html            # Credit Ledger underwriting UI
│   ├── script.js             # API client, preset loader, gauge & SHAP bar renderer
│   └── style.css             # Dark editorial ledger stylesheet
├── tests/
│   └── test_app.py           # API, SHAP, validation & CORS test suite
├── credit_risk_model.pkl     # Trained CalibratedClassifierCV (5-fold XGBoost pipeline)
├── best_threshold.pkl        # F1-optimized classification threshold (0.6952)
├── credit_risk_dataset.csv   # Training/evaluation dataset
├── Credit_Risk.ipynb         # EDA, model training, calibration & SHAP exploration notebook
├── requirements.txt          # Python runtime dependencies
├── runtime.txt               # Python runtime pin (python-3.11.9)
├── .python-version           # Python version pin (3.11.9)
├── render.yaml               # Render web service blueprint
├── Dockerfile                # Containerized deployment configuration
└── .env.example              # Environment variable template
```

---

## Local Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/Souvikh07/Credit-Risk-Assesment-using-SHAP.git
cd Credit-Risk-Assesment-using-SHAP
```

### 2. Create a Python 3.11 virtual environment and install dependencies

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Available variables in `.env.example`:

| Variable | Default | Description |
| --- | --- | --- |
| `APP_ENV` | `development` | Runtime environment label |
| `PORT` | `8000` | Port bound by Uvicorn |
| `MODEL_PATH` | `credit_risk_model.pkl` | Path to calibrated model pickle |
| `THRESHOLD_PATH` | `best_threshold.pkl` | Path to classification threshold pickle |
| `CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |

### 4. Run the application

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Open [http://localhost:8000](http://localhost:8000) in your browser, or explore the OpenAPI docs at [http://localhost:8000/docs](http://localhost:8000/docs).

---

## API Endpoints

- `GET /health` — Service readiness and loaded threshold check.
- `POST /predict` — Predicts default probability, binary verdict, and sorted per-feature TreeSHAP explanations.

Example `POST /predict` request:

```json
{
  "person_age": 30,
  "person_income": 600000,
  "person_home_ownership": "RENT",
  "person_emp_length": 5,
  "loan_intent": "PERSONAL",
  "loan_grade": "A",
  "loan_amnt": 100000,
  "loan_int_rate": 11.5,
  "loan_percent_income": 0.17,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 6
}
```

---

## Running Tests

```bash
pip install pytest httpx
pytest -v
```

---

## Deployment

### Render (`render.yaml`)

1. Push this repository to GitHub.
2. In the [Render Dashboard](https://dashboard.render.com), choose **New + -> Blueprint** (or **Web Service**) and connect the repository.
3. Render automatically reads `render.yaml`, builds with `pip install -r requirements.txt` on Python `3.11.9`, health-checks `/health`, and starts `uvicorn main:app --host 0.0.0.0 --port $PORT`.

### Docker

```bash
docker build -t credit-ledger .
docker run -p 8000:8000 --env-file .env.example credit-ledger
```

---

## Credits & Attribution

- Original project and model training notebook by **Tanishq** ([tanishq-latent/Credit-Risk-Assesment-using-SHAP](https://github.com/tanishq-latent/Credit-Risk-Assesment-using-SHAP)).
- Customized and extended with dependency/runtime fixes, CORS & environment configuration, Pydantic v2 validation, live TreeSHAP feature attribution in the API and UI, automated tests, and container/deployment configuration.
