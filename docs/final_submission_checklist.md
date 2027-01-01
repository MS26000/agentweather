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

- [ ] Hourly workflow completes successfully
- [ ] Daily training workflow completes successfully
- [ ] CI workflow completes successfully
- [ ] Ingestion writes raw and feature rows
- [ ] Forecast ledger contains all eight metrics
- [ ] Latest forecast has no missing values
- [ ] Alert/report/drift logs are writable

## Dashboard

- [ ] Forecast tab displays latest complete forecast
- [ ] Current-vs-forecast comparison is visible
- [ ] Forecast timeline is visible
- [ ] Alert banner displays the highest active alert
- [ ] Report and alerts tab loads
- [ ] Agent activity and model status load
- [ ] Drift health and event table load
- [ ] Explanation tab loads precomputed routed-model explanations
- [ ] EDA reports render
- [ ] Data freshness status is visible
- [ ] Footer links to GitHub, LinkedIn, Hugging Face, and email
- [ ] Mobile layout is readable

## Final submission

- [ ] Repository URL is included
- [ ] Dashboard URL is included
- [ ] Project report is included
- [ ] Dashboard screenshot is added to LinkedIn
- [ ] Project description is accurate and evidence-based
