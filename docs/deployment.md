# Streamlit Community Cloud deployment

## Repository settings

- Repository: `MS26000/agentweather`
- Branch: `main`
- Main file: `app.py`
- Python: 3.12
- Requirements: root `requirements.txt`

Community Cloud detects the root `requirements.txt` automatically.

## Secrets

In the app's Advanced settings, paste:

```toml
HOPSWORKS_HOST = "eu-west.cloud.hopsworks.ai"
HOPSWORKS_PROJECT = "your-project"
HOPSWORKS_API_KEY = "your-api-key"
```

Use the same project and API key as the hourly forecast workflow. Do not commit
the real values.

## Deployment steps

1. Open `https://share.streamlit.io/`.
2. Choose **Create app** and **Yup, I have an app**.
3. Select `MS26000/agentweather`, branch `main`, and `app.py`.
4. Set Python 3.12 and paste the secrets.
5. Deploy and confirm the app opens.

## Post-deployment checks

- The Forecast tab loads the latest forecast ledger row.
- The Report & alerts tab loads the latest report.
- The Drift tab loads measurements.
- The Explanations tab loads precomputed routed-model explanations.
- The EDA tab renders the stored HTML reports.
- The app shows a data-access warning instead of crashing if a feature group is
  unavailable.

The real public deployment requires a Streamlit Community Cloud account and
authorization to the GitHub repository. This repository is prepared for that
manual final step.
