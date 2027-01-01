# AgentWeather final submission checklist

## Required links

- [ ] Public dashboard: https://agentweather-ms26000.streamlit.app/
- [ ] GitHub repository: https://github.com/MS26000/agentweather
- [ ] Project report: `docs/project_report.md`
- [ ] README: `README.md`

## Repository and security

- [ ] Repository is public
- [ ] `.env` is ignored
- [ ] No API keys or secrets are committed
- [ ] `main` branch protection is enabled
- [ ] Repository license is present

## Automated system

- [x] Hourly workflow completes successfully
- [x] Daily training workflow completes successfully
- [x] CI workflow completes successfully
- [x] Ingestion writes raw and feature rows
- [x] Forecast ledger contains all eight metrics
- [x] Latest forecast has no missing values
- [x] Alert/report/drift logs are writable

## Dashboard

- [x] Forecast tab displays latest complete forecast
- [x] Current-vs-forecast comparison is visible
- [x] Forecast timeline is visible
- [x] Alert banner displays the highest active alert
- [x] Report and alerts tab loads
- [x] Agent activity and model status load
- [x] Drift health and event table load
- [x] Explanation tab loads precomputed routed-model explanations
- [x] EDA reports render
- [x] Data freshness status is visible
- [x] Footer links to GitHub, LinkedIn, Hugging Face, and email
- [x] Mobile layout is readable

## Final submission

- [x] Repository URL is included
- [x] Dashboard URL is included
- [x] Project report is included
- [ ] Dashboard screenshot is added to LinkedIn
- [ ] Project description is accurate and evidence-based
