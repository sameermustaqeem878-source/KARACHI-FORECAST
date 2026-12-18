# Karachi Weather & Air Quality Forecast

End-to-end ML pipeline that forecasts six metrics for Karachi, **24 hours ahead**, every hour:
AQI, temperature, precipitation (mm and rain probability), humidity, UV index, wind (speed and direction).

Stack: Python 3.10, Hopsworks (Feature Store + Model Registry), scikit-learn / statsmodels / PyTorch,
LangGraph + Groq (agents), GitHub Actions (CI/CD), Streamlit (dashboard).

## Architecture

```
OpenWeather + AQICN + Open-Meteo
        |  (hourly, GitHub Actions)
        v
 Feature pipeline: fuse -> time-align -> impute -> features -> Hopsworks Feature Store
        |
        v
 LangGraph graph (one run per hour):  Forecast -> Alert -> Weather Report -> Drift
        |                                                         |
        v                                                         v
 Forecast Ledger + logs (Feature Store)              drift found -> triggers training workflow
                                                                  |
 Daily training (GitHub Actions) -> Model Registry (champion replaced only if better)
        |
        v
 Streamlit dashboard (forecasts, report, alerts, EDA, SHAP/LIME, drift, failures)
```

## Repository layout

| Path | Purpose |
|---|---|
| `src/sources.py` | API clients (OpenWeather, AQICN, Open-Meteo) |
| `src/fuse.py`, `src/impute.py`, `src/features.py` | Fusing, imputation, feature engineering |
| `src/feature_pipeline.py`, `src/backfill.py` | Hourly ingestion and historical backfill |
| `src/store.py` | Storage layer (local CSV or Hopsworks) |
| `src/models/` | Ridge / Random Forest (`classical.py`), SARIMAX (`sarimax.py`), LSTM (`lstm.py`) |
| `src/train.py`, `src/evaluate.py`, `src/registry.py` | Training, metrics, champion/challenger logic |
| `src/explain.py` | SHAP and LIME for champions |
| `src/agents/` | Forecast, Alert, Report, Drift agents + LangGraph graph + logging |
| `src/run_hourly.py` | Hourly entry point (features, then agents) |
| `app/streamlit_app.py` | Dashboard |
| `.github/workflows/` | `hourly.yml`, `daily_train.yml`, `train_on_drift.yml` |

## Data, fusion and imputation

### Sources
OpenWeather (current weather + air pollution), AQICN, Open-Meteo (weather, UV, air quality, and years of history used for the backfill). Wind speed is stored in km/h (OpenWeather m/s is multiplied by 3.6).

### Fusion (`src/fuse.py`)
All sources are converted to UTC, floored to the hour and fused into **one record per hour**. The per-source columns (`temp_ow`, `temp_om`, ...) are kept in `raw_observations`.

* temperature, humidity, wind speed, pressure, precipitation: **mean** of the sources that have a value
* wind direction: **circular mean** (350 deg and 10 deg average to 0 deg, not 180)
* UV index: Open-Meteo only
* AQI is never averaged (sources use different methods). Priority: (1) AQICN station, (2) Open-Meteo US AQI, (3) US AQI computed from OpenWeather PM2.5. The column `aqi_source` records which one was used.
* PM2.5 / PM10: first available of OpenWeather, Open-Meteo; O3 / NO2: OpenWeather (AQICN pollutant values are sub-indices, not ug/m3, so they are not mixed in)
* **AQICN for Karachi is offline:** the nearest station (US Consulate, uid 11790) has not reported since **4 March 2025**. A stale-reading guard skips AQICN when its timestamp is old, so AQI comes from Open-Meteo, which is also what the historical backfill uses (training and live data stay consistent).

### Imputation (`src/impute.py`)
1. Reindex to a strict hourly grid, so every missing hour becomes an explicit empty row.
2. Wind direction is converted to sin/cos first (359 and 1 degrees interpolate correctly).
3. Short gaps (up to **6 h**): linear interpolation, only inside the data, never extrapolated.
   Precipitation: gaps up to **3 h** are filled with 0 mm.
4. Longer gaps: copy the value from the same hour of the previous day (shift 24 h).
5. Anything still missing stays empty; such rows are dropped at training time.
6. `n_imputed` stores how many base columns were missing in that row before imputation (kept as a feature).
7. Values are clipped to physical ranges (humidity 0-100, no negative AQI / precipitation / UV / wind / pollutants).

### Features (`src/features.py`)
* **Base:** aqi, temperature, precipitation, humidity, uv_index, wind_speed, pressure, pm2_5, pm10, o3, no2, wind_sin, wind_cos
* **Time:** hour, day, month, day of week, sin/cos of hour and of month
* **Derived:** 1 h and 3 h change (diff1, diff3) of aqi, temperature, humidity, wind_speed, pressure, pm2_5, uv_index; rolling mean and std over 3, 6, 24 h of aqi, temperature, humidity, wind_speed, pressure, pm2_5; 24 h lag of the main variables; 24 h precipitation sum; `n_imputed`
* **Targets:** `target_X = X` shifted by 24 h (aqi, temperature, precipitation, humidity, uv_index, wind_speed, wind_sin, wind_cos) and `target_rain` (rain if precipitation >= 0.1 mm). The newest 24 rows have no target yet; these are the **forecast rows**.

## Models

Per metric three families are trained and compared with a **time-based split** (older rows train, the last 42 days validate, no shuffling):

* **Ridge / Random Forest** (classical; they predict the change from now to +24 h)
* **SARIMAX** (statistical; rolling 24 h-ahead validation on a 720 h window)
* **LSTM** (PyTorch; sequence of the last 24 hours, 64 hidden units)
* **Naive baseline:** the value 24 h before the target time, i.e. the current value (persistence).

Metrics: RMSE, MAE, R². Rain probability uses a classifier (Brier score, AUC).

### Validation RMSE (Dec 2026 run, 1009 validation hours)

| Metric | Naive | Random Forest | Ridge | SARIMAX | Champion |
|---|---|---|---|---|---|
| AQI | 21.9 | 17.8 | **16.6** | 20.1 | Ridge |
| Temperature | 1.38 | 1.36 | 1.34 | 1.33 | Ridge (kept; gain below the 1% rule for replacement) |
| Humidity | 17.0 | 15.2 | **14.6** | 17.1 | Ridge |
| Precipitation (mm) | 0.070 | 0.062 | 0.053 | **0.013** | SARIMAX |
| UV index | 0.125 | 0.129 | 0.170 | 0.131 | **Naive** |
| Wind speed | 3.10 | 2.77 | 2.64 | **2.57** | SARIMAX |

* Rain probability classifier: Brier 0.0159 vs naive 0.0278, AUC 0.84.
* **LSTM underperformed** the naive baseline on all metrics with about one year of hourly data, so it is never promoted. It stays in the comparison.
* **UV index:** no model beats naive (UV is almost a pure daily cycle), so the Forecast agent uses the naive value and logs `naive_fallback`.
* The precipitation SARIMAX score was computed on a subset of validation points, so its very small RMSE should be read with care.

### Model Registry and champion rule
Every trained model is registered in the Hopsworks Model Registry (`kf_<name>_<version>`). A challenger replaces the champion only if its validation error is better by at least **1%** (`MIN_IMPROVEMENT = 0.01`). The champion is re-scored only on data after its own training end, so the comparison stays fair. A champion that does not beat naive gets `beats_naive = False`, and naive is used for that metric.

## Agents (one LangGraph graph)

`Forecast -> Alert -> Weather Report -> Drift`, four nodes of one graph sharing one state.

| Agent | What it does |
|---|---|
| Forecast | Loads the champions, predicts the next 24 h for every metric, writes the **Forecast Ledger**. Falls back to naive for a metric if a model fails or returns NaN. |
| Alert | Applies fixed threshold rules to the 24 h forecast (table below). Only **new or escalated** alerts are worded by the Groq LLM for three audiences (public, sensitive groups, outdoor workers); if the LLM fails or answers invalid JSON, a template text is used. Cleared alerts are logged too. |
| Weather Report | Writes a daily news-style report (and an extra one when a new alert appears) with Groq; template fallback. |
| Drift | Data drift: PSI (10 quantile bins) of the last 7 days vs the 30 days before, threshold 0.25 on at least 3 features. Model drift: rolling 72 h MAE / validation MAE above 1.5 on at least 2 metrics. 24 h cooldown, then it triggers `train_on_drift.yml`. |

### Alert rules

The LLM never decides whether an alert exists; it only words the advice. Per group, the highest matching tier wins.

| Group | Metric | Watch | Warning | Danger | Emergency |
|---|---|---|---|---|---|
| Air quality | AQI >= | 101 | 151 | 201 | 301 |
| Heat | temperature (C) >= | | 36 | 40 | |
| Cold | temperature (C) <= | 10 | | | |
| Rain | precipitation (mm/h) >= | | 2.5 | 10 | |
| Rain chance | rain probability (%) >= | 60 | | | |
| Humid | humidity (%) >= | 85 | | | |
| Dry | humidity (%) <= | 20 | | | |
| UV | UV index >= | 6 | 8 | 11 | |
| Wind | wind speed (km/h) >= | | 40 | 60 | |

The alert window is the continuous run of hours around the peak that meet the threshold (not the whole 24 h).

LLM: Groq `openai/gpt-oss-20b`. Logs (all stored in the Feature Store): Forecast Ledger, agent call log, failure log, drift log, alerts, reports, agent activity, explanations.

## CI/CD (GitHub Actions)

| Workflow | When | What |
|---|---|---|
| `hourly.yml` | every hour (minute 07 UTC) + manual | feature pipeline, then the agent graph |
| `daily_train.yml` | 02:30 Karachi time + manual | train all models, update the registry, run SHAP/LIME |
| `train_on_drift.yml` | triggered by the Drift agent | same training, with the drift reason logged |

## Setup (local)

```powershell
git clone https://github.com/sameermustaqeem878-source/karachi-forecast
cd karachi-forecast
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
```

Create a `.env` file (never commit it; it is in `.gitignore`):

```
OPENWEATHER_KEY=...
AQICN_TOKEN=...
GROQ_API_KEY=...
HOPSWORKS_API_KEY=...
HOPSWORKS_PROJECT=...
LAT=24.8607
LON=67.0011
```

Check the keys: `python -m src.check_keys`

Run against Hopsworks (the default backend is local CSV in `data_store/`):

```powershell
$env:STORE_BACKEND="hopsworks"
python -m src.backfill --days 365      # historical data, once
python -m src.train --skip-lstm        # train (drop the flag to include LSTM)
python -m src.explain                  # SHAP / LIME
python -m src.run_hourly               # one hourly run
streamlit run app/streamlit_app.py     # dashboard
```

## Deployment steps

### 1. GitHub Actions
1. Push the repo to GitHub (check `git status`: no `.env`, `data_store/`, root `models/`).
2. Repo **Settings -> Secrets and variables -> Actions -> New repository secret**. Add: `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `OPENWEATHER_KEY`, `AQICN_TOKEN`, `GROQ_API_KEY`, `LAT`, `LON`.
3. **Actions** tab: run `hourly-features-and-agents` once manually, then `daily-training` once.
4. In Hopsworks **Jobs**, check that the materialization jobs are *Finished*.

### 2. Streamlit Community Cloud
1. Go to https://share.streamlit.io and choose **Create app**.
2. Repository `karachi-forecast`, branch `main`, main file `app/streamlit_app.py`.
3. **Advanced settings:** Python 3.10, and under **Secrets**:
   ```toml
   STORE_BACKEND = "hopsworks"
   HOPSWORKS_API_KEY = "..."
   HOPSWORKS_PROJECT = "..."
   ```
4. Deploy. The first load takes 1-2 minutes because the Hopsworks tables are read.
5. The app installs `app/requirements.txt` (separate from the root one).

## Dashboard pages

Dashboard (24 h forecasts + news report), Alerts / Agent Activity, Reports, Forecast details, Agent logs, Drift events and metrics, Failed agent calls, Models, EDA, Explainability (SHAP / LIME), Settings.

## Known limitations and lessons learned

* **AQICN Karachi station is offline** (since March 2025). AQI comes from Open-Meteo / OpenWeather, i.e. modelled air-quality data, not a ground sensor.
* **LSTM does not beat naive** with about one year of hourly data; the classical models and SARIMAX are the champions.
* **GitHub cron is not exact.** Scheduled runs on the free tier can start late or be skipped under load. Manual runs work any time; an external trigger (for example cron-job.org calling the workflow dispatch API) would make it exact.
* **Hopsworks free tier (6 CPU cores):**
  * every insert starts a Spark job, so inserts are batched (all logs go into one feature group, `kf_logs`, one insert per run) and each insert waits for its job;
  * the automatic `compute_stats` jobs are switched off because they overlapped with the next insert and used up the quota;
  * an occasional materialization job still fails (transient pod / quota error). No data is lost: it stays queued and the next successful job writes it. The code prints a warning and continues.
* **Hudi upsert bug:** with a timestamp as first primary key, updating an existing hour crashed with `ClassCastException`. Fixed with a numeric `ts` column (epoch seconds) as precombine key (new feature-group versions `forecasts_3`, `weather_features_2`, `raw_observations_3`).
* **Drift:** with real data PSI sometimes flags about five features (seasonal change between November and December). The 24 h cooldown prevents repeated training.
* The humidity and wind tiles on the dashboard show 24 h average / maximum, not the current reading.
* The Hopsworks client 5.3.1 vs backend 5.2.5 warning is harmless.

## Security

Keys live only in `.env` (local, ignored by git), GitHub Actions secrets and Streamlit secrets. 