# AgentWeather Project Report

## 1. Objective

AgentWeather forecasts Lahore weather and air quality 24 hours ahead. The system
combines hourly ingestion, feature engineering, model routing, agentic reasoning,
monitoring, explainability, and a public dashboard.

## 2. Data sources

- Open-Meteo weather and air-quality APIs
- OpenWeather current weather and air-pollution history
- AQICN Lahore and regional station feeds

The feature pipeline aligns sources to UTC hourly timestamps. Open-Meteo is the
priority source for weather values, with OpenWeather used as a fallback. Air-quality
sources remain separate rather than being averaged, preserving source identity.

## 3. Feature engineering and imputation

The pipeline:

- creates one row per UTC hour
- computes wind direction sine/cosine
- computes local hour, day-of-week, month, hour sine/cosine, and day-of-year
- computes one-, three-, six-, and 24-hour derived features
- creates lag features
- computes US AQI from PM2.5 and PM10
- interpolates only short continuous gaps, limited to three hours
- preserves precipitation as a non-imputed target

Raw observations and engineered features are stored in separate Hopsworks feature
groups. The feature-store version is fixed by `FG_VERSION`.

## 4. Training and model choice

Targets are built by shifting source observations 24 hours ahead. A time-based
train/validation split prevents future information from entering training.

Candidates:

- naive persistence baseline
- Ridge
- Random Forest
- LSTM
- SARIMAX

The daily trainer evaluates candidates on validation data and routes each target
independently. A challenger replaces the current model only when it improves by at
least the configured margin. The router and candidate artifacts are stored in the
Hopsworks Model Registry.

The current live router uses Ridge, Random Forest, LSTM, and baseline routing for
different targets. SARIMAX is now available to the daily comparison pipeline.

## 5. Agentic layer

The LangGraph graph contains:

1. Forecast Agent: loads the routed models and writes the Forecast Ledger.
2. Alert Agent: applies fixed hazard rules and creates audience-specific advice.
3. Report Agent: writes a concise news-style report with Groq and template fallback.
4. Drift Agent: checks model error and feature distribution drift.

The graph persists state in Hopsworks feature groups. Forecasts are deduplicated by
issue hour, and reports are triggered for new alerts or once per day.

## 6. Monitoring and logging

The system stores:

- `forecast_ledger`: forecast, persistence, model, version, target time, actual
- `alert_log`: alert severity, headline, detail, audience messages, source
- `report_log`: report headline, body, trigger, source
- `agent_call_log`: prompt, response, latency, status, error
- `drift_metrics`: per-check model/data scores and thresholds
- `drift_log`: drift event, action, score, threshold
- `model_explanations`: precomputed feature impact, rank, method, candidate, and
  training period for each routed target

The workflow writes actual outcomes back to the ledger as target hours resolve.

## 7. Drift detection

Model drift compares recent forecast error with the validation/reference error.
Data drift uses PSI between the live feature window and a seasonal training
reference. A noise floor derived from reference-period windows reduces false alarms.

When drift crosses thresholds, the job can open a GitHub issue and dispatch the
training workflow. A 24-hour cooldown suppresses repeated requests.

## 8. Explainability

The daily training workflow computes explanations while candidates and fitted
validation data are already loaded. It publishes compact explanation rows to the
`model_explanations` Hopsworks feature group. The public dashboard reads these rows
instead of downloading routed model artifacts.

The dashboard displays:

- SHAP mean absolute impact for Ridge and Random Forest candidates
- local permutation impact for LSTM sequence inputs
- a baseline explanation for naive-routed targets

This design keeps explanation generation accurate while preventing large model
downloads from consuming Community Cloud startup memory.

## 9. Issues and fixes

Key production failures and fixes:

- AQICN returned `"-"` for a numeric AQI field. The source parser now converts
  non-numeric values to missing values before float conversion.
- The newest feature hour could be incomplete. Forecast jobs now select the latest
  complete hour with all model inputs.
- A bad utility import caused an agent graph import failure. The unused imports were
  removed.
- Hopsworks online schema rejected overlong LLM prompt/response fields. Call-log
  values are truncated before ingestion.
- Report bodies longer than the online schema limit are shortened before insertion.
- Opening the live Explanation tab previously loaded large registered artifacts.
  Explanations are now precomputed during training and read from Hopsworks.
- Streamlit used deprecated rendering APIs. The dashboard now uses current width
  and iframe APIs.

## 10. Agent performance and fallbacks

Alert and report generation use Groq when available. Failed calls are logged with
status, latency, model, and error. Invalid JSON and number-preservation checks
force a template fallback.

The alert rules remain deterministic and are not dependent on an LLM. This keeps
hazard detection available when the API is unavailable.

## 11. Automation

GitHub Actions runs:

- hourly ingestion plus the agent graph
- daily model training and registry routing
- CI compilation and focused tests on pushes/pull requests

The training workflow can also be dispatched by drift detection.

## 12. Deployment and verification

The public dashboard is deployed at:

https://agentweather-ms26000.streamlit.app/

The repository is:

https://github.com/MS26000/agentweather

The final verification checklist includes:

- CI compilation and focused tests
- successful hourly forecast workflow
- successful daily training workflow
- live Hopsworks feature-store access
- complete latest forecast ledger values
- public dashboard load and section navigation
- mobile-responsive layout and profile links

## 13. Current limitations

- The dashboard requires live Hopsworks credentials.
- LSTM explainability is permutation-based, not SHAP.
- SARIMAX is integrated but should be observed in production routing before making
  claims about its relative performance.
- Live model performance should be refreshed as new resolved forecasts accumulate.
