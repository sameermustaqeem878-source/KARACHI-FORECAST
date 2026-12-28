# 🌦️ Karachi Weather & Air Quality Forecast

An end-to-end **Machine Learning and Agentic AI platform** designed to forecast weather conditions and air quality in Karachi, Pakistan, up to **24 hours ahead**. The system automatically collects data from multiple APIs, performs data fusion and feature engineering, trains and evaluates forecasting models, and generates intelligent weather alerts and reports.

The platform combines traditional machine learning, time-series forecasting, and multi-agent AI workflows to deliver automated, data-driven weather intelligence.

## 🎯 Forecasting Capabilities

The system forecasts the following weather and air-quality metrics:

| Metric | Description |
|---|---|
| AQI | Air Quality Index |
| Temperature | Temperature in °C |
| Precipitation | Expected rainfall in mm |
| Rain Probability | Probability of rainfall (%) |
| Humidity | Relative humidity (%) |
| UV Index | Ultraviolet radiation level |
| Wind Speed | Wind speed in km/h |
| Wind Direction | Predicted wind direction |

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.10 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Time-Series Forecasting | SARIMAX, Statsmodels |
| Deep Learning | PyTorch, LSTM |
| AI Agents | LangGraph |
| LLM Integration | Groq |
| Feature Store | Hopsworks |
| Model Registry | Hopsworks Model Registry |
| Explainable AI | SHAP, LIME |
| Dashboard | Streamlit |
| Automation | GitHub Actions |
| Data Sources | OpenWeather, AQICN, Open-Meteo |

---

## 🏗️ System Architecture

The platform follows an automated hourly forecasting pipeline integrated with a multi-agent AI workflow.

```text
       WEATHER & AIR QUALITY DATA SOURCES
    OpenWeather | AQICN | Open-Meteo
                    |
                    v
          DATA COLLECTION PIPELINE
                    |
                    v
       DATA FUSION & TIME ALIGNMENT
                    |
                    v
       IMPUTATION & FEATURE ENGINEERING
                    |
                    v
          HOPSWORKS FEATURE STORE
                    |
                    v
             LANGGRAPH WORKFLOW
                    |
       +------------+------------+
       |            |            |
       v            v            v
    FORECAST      ALERT       WEATHER
     AGENT        AGENT       REPORT AGENT
       |            |            |
       +------------+------------+
                    |
                    v
               DRIFT AGENT
                    |
           +--------+--------+
           |                 |
           v                 v
       LOGGING          DRIFT DETECTED
                             |
                             v
                      MODEL RETRAINING
                             |
                             v
                      MODEL REGISTRY
                             |
                             v
                    STREAMLIT DASHBOARD
```

### Automated Pipeline

1. Collect weather and air-quality observations from multiple APIs.
2. Align observations into an hourly dataset.
3. Handle missing values and perform data fusion.
4. Generate time-based and statistical features.
5. Store processed data in Hopsworks Feature Store.
6. Generate 24-hour forecasts using registered champion models.
7. Evaluate forecast conditions and generate alerts.
8. Generate AI-powered weather reports.
9. Monitor data and model drift.
10. Log agent activities, forecasts, failures, and reports.

---

## 📁 Repository Structure

```text
KARACHI-FORECAST/
│
├── .github/
│   └── workflows/
│       ├── hourly.yml
│       ├── daily_train.yml
│       ├── train_on_drift.yml
│       └── backfill.yml
│
├── .streamlit/
│
├── app/
│   ├── dashboard.py
│   ├── streamlit_app.py
│   ├── ui.py
│   └── requirements.txt
│
├── src/
│   ├── agents/
│   │   ├── forecast.py
│   │   ├── alert.py
│   │   ├── report.py
│   │   ├── drift.py
│   │   ├── graph.py
│   │   ├── common.py
│   │   ├── llm.py
│   │   └── logs.py
│   │
│   ├── models/
│   │   ├── classical.py
│   │   ├── sarimax.py
│   │   └── lstm.py
│   │
│   ├── config.py
│   ├── sources.py
│   ├── fuse.py
│   ├── impute.py
│   ├── features.py
│   ├── feature_pipeline.py
│   ├── history.py
│   ├── store.py
│   ├── train.py
│   ├── evaluate.py
│   ├── registry.py
│   ├── explain.py
│   ├── backfill.py
│   ├── run_hourly.py
│   └── ...
│
├── requirements.txt
├── requirements-train.txt
├── requirements-dev.txt
└── README.md
```

---

## 🌐 Data Sources

The platform integrates three external data providers.

| Source | Data |
|---|---|
| OpenWeather | Weather conditions and air pollution |
| AQICN | Air Quality Index and station information |
| Open-Meteo | Weather, UV, air quality, and historical data |

### Data Fusion

Data from different sources is converted to UTC and aligned into hourly records.

- Temperature, humidity, wind speed, pressure, and precipitation use the mean of available sources.
- Wind direction uses circular mean to avoid incorrect averaging around 0°/360°.
- UV index uses Open-Meteo.
- AQI is selected using source priority rather than averaging incompatible AQI measurements.
- Pollutant measurements are retained from supported sources.

### Missing Data Handling

The imputation pipeline:

1. Creates a strict hourly time index.
2. Converts wind direction into sine and cosine components.
3. Uses linear interpolation for short gaps up to 6 hours.
4. Fills short precipitation gaps up to 3 hours with zero.
5. Uses previous-day observations for longer gaps.
6. Preserves unresolved missing values for training-time filtering.
7. Clips values to physically valid ranges.

The `n_imputed` feature tracks the number of missing base columns before imputation.

---

## ⚙️ Feature Engineering

The feature pipeline generates multiple categories of predictive features.

**Base features**
- AQI
- Temperature
- Precipitation
- Humidity
- UV Index
- Wind speed and direction
- Pressure
- PM2.5 and PM10
- O3 and NO2

**Time-based features**
- Hour, day, month, and day of week
- Cyclical hour and month encoding using sine and cosine

**Statistical features**
- 1-hour and 3-hour changes
- Rolling mean and standard deviation over 3, 6, and 24 hours
- 24-hour lag features
- 24-hour precipitation sum

**Forecast targets**

Target values are shifted 24 hours into the future. The latest 24 hourly records are used to generate future forecasts.

---

## 🤖 Machine Learning Models

The platform compares multiple forecasting approaches for each metric.

| Model | Description |
|---|---|
| Ridge Regression | Regularized linear regression |
| Random Forest | Ensemble-based machine learning |
| SARIMAX | Statistical time-series forecasting |
| LSTM | Deep learning sequence model |
| Naive Baseline | Persistence-based forecasting |

### Model Evaluation

Models are evaluated using a chronological time-based split. The last 42 days are reserved for validation, avoiding random shuffling and future-data leakage.

**Evaluation metrics:**
- RMSE
- MAE
- R²
- Brier Score
- AUC

### Validation Results

*Recorded December 2026 experiment — 1,009 validation hours.*

| Metric | Naive | Random Forest | Ridge | SARIMAX | Champion |
|---|---:|---:|---:|---:|---|
| AQI | 21.9 | 17.8 | **16.6** | 20.1 | Ridge |
| Temperature | 1.38 | 1.36 | 1.34 | 1.33 | Ridge* |
| Humidity | 17.0 | 15.2 | **14.6** | 17.1 | Ridge |
| Precipitation | 0.070 | 0.062 | 0.053 | **0.013** | SARIMAX |
| UV Index | **0.125** | 0.129 | 0.170 | 0.131 | Naive |
| Wind Speed | 3.10 | 2.77 | 2.64 | **2.57** | SARIMAX |

*Temperature: Ridge was retained because the SARIMAX improvement did not meet the 1% replacement rule.*

**Additional observations:**
- Rain probability classifier: Brier score 0.0159 vs naive 0.0278; AUC 0.84.
- LSTM underperformed the naive baseline with approximately one year of hourly data.
- UV forecasting uses the naive fallback because other models did not outperform the baseline.
- Precipitation SARIMAX validation used a subset of points, so its low RMSE requires cautious interpretation.

### Champion Model Selection

The Hopsworks Model Registry stores trained models using versioned names.

A challenger replaces the existing champion only when its validation error improves by at least 1%.

```python
MIN_IMPROVEMENT = 0.01
```

Models that do not outperform the naive baseline use the naive forecasting fallback.

---

## 🧠 Multi-Agent AI System

The platform uses LangGraph to coordinate four specialized AI agents through a shared workflow state.

### 1. Forecast Agent

- Loads registered champion models.
- Generates forecasts for the next 24 hours.
- Uses naive fallback when model predictions fail or return invalid values.
- Stores predictions in the Forecast Ledger.

### 2. Alert Agent

- Evaluates forecast conditions using predefined threshold rules.
- Identifies new, escalated, and cleared alerts.
- Uses Groq to generate understandable alert messages.
- Produces guidance for the general public, sensitive groups, and outdoor workers.
- Uses template-based messages if the LLM fails.

### 3. Weather Report Agent

- Generates news-style weather reports.
- Summarizes upcoming weather and air-quality conditions.
- Generates additional reports when new alerts appear.
- Uses template fallback when the LLM is unavailable.

### 4. Drift Detection Agent

Monitors both data drift and model performance drift.

**Data drift**
- PSI-based monitoring.
- Compares the latest 7 days against the preceding 30 days.
- Uses a threshold of 0.25 on at least three features.

**Model drift**
- Monitors rolling 72-hour MAE.
- Compares performance against validation MAE.
- Triggers retraining when the ratio exceeds 1.5 on at least two metrics.

A 24-hour cooldown prevents repeated retraining triggers.

### LLM Integration

The agents use Groq with:

`openai/gpt-oss-20b`

The LLM is responsible for generating natural-language reports and alert messages. Alert detection itself remains rule-based.

### Agent Logging

The system maintains logs for:

- Forecast Ledger
- Agent execution activity
- Agent call history
- Failed agent calls
- Drift events
- Weather alerts
- Generated reports
- Model explanations

---

## 🚨 Alert Thresholds

The alert system evaluates forecast values against predefined thresholds.

| Category | Metric | Watch | Warning | Danger | Emergency |
|---|---|---:|---:|---:|---:|
| Air Quality | AQI | 101 | 151 | 201 | 301 |
| Heat | Temperature °C | — | 36 | 40 | — |
| Cold | Temperature °C | 10* | — | — | — |
| Rain | Precipitation mm/h | — | 2.5 | 10 | — |
| Rain Chance | Probability % | 60 | — | — | — |
| Humidity | Humidity % | 85 | — | — | — |
| Dry Conditions | Humidity % | 20* | — | — | — |
| UV | UV Index | 6 | 8 | 11 | — |
| Wind | Wind Speed km/h | — | 40 | 60 | — |

*For cold and dry conditions, the threshold is a lower-bound trigger.*

The system identifies continuous periods around the peak forecast hour that meet the alert threshold.

---

## 🔄 Automation & CI/CD

GitHub Actions automates data processing, model training, and agent execution.

| Workflow | Schedule / Trigger | Responsibility |
|---|---|---|
| `hourly.yml` | Every hour + manual | Feature pipeline and AI agent execution |
| `daily_train.yml` | Daily at 02:30 Karachi time + manual | Model training, evaluation, registry updates, SHAP/LIME |
| `train_on_drift.yml` | Drift-triggered | Automatic model retraining |
| `backfill.yml` | Manual | Historical data backfill |

---

## 📊 Streamlit Dashboard

The Streamlit dashboard provides an interactive interface for monitoring forecasts and system operations.

**Dashboard modules include:**

- 24-hour weather and air-quality forecasts
- Weather news-style reports
- Alerts and agent activity
- Forecast details
- Agent execution logs
- Failed agent calls
- Drift monitoring and metrics
- Model registry information
- Exploratory Data Analysis
- SHAP and LIME explainability
- Settings

---

## 🚀 Installation & Local Setup

### Prerequisites

- Python 3.10
- Git
- Hopsworks account (for cloud storage and model registry)
- API credentials for supported data providers

### 1. Clone Repository

```bash
git clone https://github.com/sameermustaqeem878-source/KARACHI-FORECAST.git
cd KARACHI-FORECAST
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements-dev.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

```env
OPENWEATHER_KEY=your_openweather_key
AQICN_TOKEN=your_aqicn_token
GROQ_API_KEY=your_groq_api_key

HOPSWORKS_API_KEY=your_hopsworks_api_key
HOPSWORKS_PROJECT=your_hopsworks_project

LAT=24.8607
LON=67.0011
```

**Important:** Never upload `.env` to GitHub. Keep all API credentials private.

### 5. Verify API Keys

```bash
python -m src.check_keys
```

### 6. Configure Hopsworks Backend

```powershell
$env:STORE_BACKEND="hopsworks"
```

### 7. Historical Data Backfill

```bash
python -m src.backfill --days 365
```

### 8. Train Models

```bash
python -m src.train --skip-lstm
```

Remove `--skip-lstm` if you want to include LSTM training.

### 9. Generate Model Explanations

```bash
python -m src.explain
```

### 10. Run Hourly Pipeline

```bash
python -m src.run_hourly
```

### 11. Launch Dashboard

```bash
streamlit run app/streamlit_app.py
```

---

## ☁️ Deployment

### GitHub Actions Deployment

1. Push the project to GitHub.
2. Open **Repository Settings → Secrets and variables → Actions**.
3. Add the following repository secrets:

```text
HOPSWORKS_API_KEY
HOPSWORKS_PROJECT
OPENWEATHER_KEY
AQICN_TOKEN
GROQ_API_KEY
LAT
LON
```

4. Open the Actions tab.
5. Run the hourly workflow manually.
6. Run the daily training workflow.
7. Verify the execution logs and Hopsworks jobs.

### Streamlit Community Cloud

1. Visit https://share.streamlit.io
2. Select **Create App**.
3. Choose the repository:

```text
sameermustaqeem878-source/KARACHI-FORECAST
```

4. Select branch `main`.
5. Set the main file:

```text
app/streamlit_app.py
```

6. Configure Python 3.10.
7. Add the following Streamlit secrets:

```toml
STORE_BACKEND = "hopsworks"
HOPSWORKS_API_KEY = "your_hopsworks_api_key"
HOPSWORKS_PROJECT = "your_hopsworks_project"
```

8. Deploy the application.

The application uses `app/requirements.txt` for its dashboard dependencies.

---

## ⚠️ Known Limitations & Engineering Decisions

- **AQICN availability:** AQICN station readings may be unavailable or stale. AQI source selection therefore uses the configured fallback logic.
- **LSTM performance:** With approximately one year of hourly observations, LSTM did not outperform the naive baseline.
- **GitHub Actions scheduling:** Scheduled workflows may start late or be skipped under platform load.
- **Hopsworks free-tier limitations:** Spark job quotas and transient materialization errors can affect inserts and background jobs.
- **Batched logging:** Agent logs are batched to reduce the number of Hopsworks insert operations.
- **Hudi upsert handling:** Numeric epoch timestamps are used as precombine keys to avoid timestamp-related upsert errors.
- **Seasonal drift:** PSI may flag seasonal changes, particularly between different months.
- **Dashboard aggregation:** Humidity and wind tiles display 24-hour average/maximum values rather than necessarily showing current readings.
- **Client compatibility:** A Hopsworks client/backend version warning may appear and should be checked against the deployed environment.

---

## 🔐 Security

API keys and credentials must remain outside version control.

- Store local credentials in `.env`.
- Keep `.env` in `.gitignore`.
- Use GitHub Actions Secrets for automated workflows.
- Use Streamlit Secrets for cloud deployment.
- Never hard-code API keys in source code.
- If a credential is accidentally pushed, revoke and regenerate it immediately.

Before pushing changes, verify:

```bash
git status
```

---

## 📌 Project Highlights

- Multi-source weather and air-quality data integration.
- Automated hourly data collection and feature engineering.
- Multiple ML and time-series forecasting models.
- 24-hour multi-metric forecasting.
- Hopsworks-powered Feature Store and Model Registry.
- Champion/challenger model selection.
- LangGraph-based multi-agent AI workflow.
- Intelligent weather alerts and AI-generated reports.
- Automated data and model drift monitoring.
- Explainable AI using SHAP and LIME.
- GitHub Actions-based automation.
- Interactive Streamlit dashboard.

---

## 👨‍💻 Author

**Muhammad Sameer Mustaqeem**

Machine Learning | Artificial Intelligence | Software Engineering

GitHub: [sameermustaqeem878-source](https://github.com/sameermustaqeem878-source)

---

*Built to transform weather and air-quality data into actionable intelligence for Karachi.*