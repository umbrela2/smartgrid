# Deployment Guide

Agent C is a standalone, form-based Streamlit application. It needs no
API keys, no local AI service, no `.env` file, and no internet connection at
runtime.

## Windows installation

```powershell
# 1. Extract the project and open PowerShell in the project folder
cd Agent_C_GitHub

# 2. Create and activate a virtual environment (recommended)
py -m venv .venv
.venv\Scripts\activate

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Verify the installation
python -c "import streamlit, pandas, numpy, sklearn, joblib, altair; print('ok')"
```

The pinned `scikit-learn==1.9.1` version is required by the saved pricing model
`models/pricing_agent.joblib`. Do not retrain the model.

## Run locally

From the project root:

```powershell
streamlit run app/demo_streamlit.py
```

Streamlit opens the app in a browser (default `http://localhost:8501`).

### Using the form

1. Confirm the sidebar shows the compatible evaluation period:
   `2013-10-28 to 2014-02-27 (123 aligned days)`.
2. Set **Households**, **PV units per household**, **Flexible demand (%)** and
   **Price sensitivity**.
3. Set the **Start date** and **End date** inside the compatible period.
4. Choose the **Simulation objective**.
5. Optionally enable **Run solar penetration scan**.
6. Click **Run Simulation**.
7. Review the results dashboard.
8. Click **Reset to Defaults** to restore the original values.

## Run the tests

```powershell
pytest -q
```

Expected: all tests pass. The suite includes Streamlit `AppTest` checks for the
form controls, validation, reset, stale-result handling and missing-file errors,
plus regression tests for the preserved simulation results and asset hashes.

## Run the evaluation

```powershell
python -m src.evaluate_c
```

This writes `data/processed/sim_results.csv` and prints the PV penetration scan
table. It does not modify the two Agent A/B CSVs or the pricing model.

## Streamlit Community Cloud

1. Push the project to a GitHub repository (suggested name
   `smartgrid-agent-c`).
2. Sign in at https://streamlit.io/cloud.
3. Click **Create a new app**.
4. Select:
   - Repository: `<YOUR_USERNAME>/smartgrid-agent-c`
   - Branch: `main`
   - Main file path: `app/demo_streamlit.py`
5. Click **Deploy**.

No secrets, API keys, or external services need to be configured. Both CSV
inputs and the pricing model are committed to the repository, so the bundled
scenario is self-contained.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| "Agent A prediction CSV not found" | `data/processed/pred_consumption.csv` missing | Restore the file from the Agent A owner |
| "Agent B prediction CSV not found" | `data/processed/pred_pv.csv` missing | Restore the file from the Agent B owner |
| "Pricing model not found" | `models/pricing_agent.joblib` missing | Restore the saved model |
| "Pricing model could not be loaded" | Wrong Scikit-learn version | Install `scikit-learn==1.9.1` |
| Date controls unavailable | CSV files did not load | Fix the CSV errors first |
| No results shown after changing a field | Results are tied to their inputs | Click **Run Simulation** again |

## Environment requirements

- Python 3.12 (tested).
- Dependencies in `requirements.txt`:
  `numpy`, `pandas`, `scikit-learn==1.9.1`, `joblib`, `matplotlib`, `streamlit`,
  `altair`, `pillow`, `pytest`.
- No AI service, model server, or network access required at runtime.
