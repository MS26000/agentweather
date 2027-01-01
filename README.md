# AgentWeather

AgentWeather is an end-to-end 24-hour weather and air-quality forecasting system for
Lahore. It ingests hourly data, stores features and raw observations in Hopsworks,
routes the best trained model per target, runs a LangGraph agent graph, and presents
forecasts, alerts, reports, drift, and explainability in Streamlit.

Public dashboard: https://agentweather-ms26000.streamlit.app/
Repository: https://github.com/MS26000/agentweather

## System

```text
OpenWeather + AQICN + Open-Meteo
            |
            v
Hourly feature pipeline -> Hopsworks Feature Store
            |
            v
Daily training -> Hopsworks Model Registry -> router
            |
            v
LangGraph: forecast -> alert -> report -> drift
            |
            v
Forecast Ledger + agent logs -> Streamlit dashboard
```

## What is implemented

- Hourly ingestion from OpenWeather, AQICN, and Open-Meteo.
- Source fusion, short-gap interpolation, derived time features, rolling windows,
  lag features, and 24-hour targets.
- Raw observations and engineered features in Hopsworks.
- Historical backfill from the same feature pipeline.
- Naive baseline, Ridge, Random Forest, LSTM, and SARIMAX candidates.
- Time-based validation and per-target model routing.
- Hopsworks Model Registry registration and router artifacts.
- LangGraph nodes for forecasting, alerting, reporting, and drift monitoring.
- Groq LLM rewording with template fallbacks.
- Forecast, alert, report, agent-call, drift-metric, and drift-event logs.
- GitHub Actions for ingestion, daily training, and CI.
- Streamlit dashboard with forecasts, reports, alerts, agent activity, drift,
  compact explanation tables, and EDA HTML reports.
- Public Streamlit deployment with live Hopsworks data.
- Daily training precomputes SHAP/permutation explanations and publishes them to
  Hopsworks, avoiding model-artifact downloads during dashboard startup.

## Local setup

Python 3.12 is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dashboard.txt
```

Create `.env` for local execution:

```text
HOPSWORKS_HOST=eu-west.cloud.hopsworks.ai
HOPSWORKS_PROJECT=your-project
HOPSWORKS_API_KEY=your-key
OPENWEATHER_API_KEY=your-key
AQICN_TOKEN=your-token
GROQ_API_KEY=your-key
LAT=31.5204
LON=74.3587
TIMEZONE=Asia/Karachi
AQICN_STATION=A540730
AQICN_REGIONAL_STATION=@11321
```

Never commit `.env`.

## Run locally

```powershell
python -m src.features.run_hourly
python -m src.agents.graph --write
python -m src.training.train --register
streamlit run app.py
```

The daily training job also generates compact explanation rows in Hopsworks.

The `--write` and `--register` flags write to Hopsworks. Run without them for dry
execution where supported.

## Dashboard deployment

The dashboard is a standard Streamlit app:

- Main file: `app.py`
- Requirements: root `requirements.txt`
- Python: 3.12

Add these Streamlit secrets:

```toml
HOPSWORKS_HOST = "eu-west.cloud.hopsworks.ai"
HOPSWORKS_PROJECT = "your-project"
HOPSWORKS_API_KEY = "your-key"
```

In Streamlit Community Cloud:

1. Open `https://share.streamlit.io/`.
2. Create an app from `MS26000/agentweather`, branch `main`, main file `app.py`.
3. Set Python 3.12 in Advanced settings.
4. Paste the secrets above.
5. Deploy.

The dashboard reads online Hopsworks feature groups. It does not need local `.env`
or a local cache when deployed.

## CI

The `ci` workflow runs on pushes and pull requests:

- installs `requirements-test.txt`
- compiles all Python files
- runs focused tests for source normalization, forecast-hour selection,
  alert rules, LLM/report fallback, feature transform, training metrics,
  call-log schema, SARIMAX, explainability, and dashboard shaping

## Repository layout

- `src/features`: source APIs, fusion, imputation, feature creation, storage
- `src/training`: dataset construction, model comparison, daily routing
- `src/models`: deployable model candidates
- `src/agents`: forecast, alert, report, drift, ledger, notifications, graph
- `src/analysis`: EDA and model explainability
- `src/dashboard`: dashboard data shaping
- `reports`: generated model metrics, predictions, and EDA HTML
- `.github/workflows`: hourly, daily training, and CI automation

## Validation and known limits

- The current dashboard depends on live Hopsworks feature groups and Model Registry
  artifacts.
- The dashboard reads precomputed explanations from Hopsworks; it does not download
  registered model artifacts when users open the Explanations tab.
- Sklearn explanations use SHAP mean absolute impact. LSTM explanations use local
  permutation impact.
- SARIMAX is a statistical candidate but is computationally heavier than sklearn
  candidates.
- The report is evidence-based and should be refreshed after a production run.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
