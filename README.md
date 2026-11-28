# Agent C - Dynamic Electricity Pricing & Community Energy Simulation

Independent Agent C of the university Smart Grid project. Agent C performs
dynamic electricity pricing, community energy simulation, and evaluation. It
consumes the exported prediction outputs of Agent A (consumption forecast) and
Agent B (solar PV forecast) as CSV files and never re-runs, retrains, or imports
Agent A or Agent B.

Agent C is now a **standalone, non-LLM, form-based application**. Every scenario
input is a visible Streamlit widget; there is no chatbot, no natural-language
scenario box, and no local or remote AI service dependency. The application runs
fully offline after the Python dependencies are installed.

Suggested repository name: `smartgrid-agent-c`
Suggested Streamlit URL: `smartgrid-agent-c.streamlit.app` (not claimed or reserved)

## Architecture

- **Agent A** (external): electricity consumption forecasting -> `data/processed/pred_consumption.csv`
- **Agent B** (external): solar PV forecasting -> `data/processed/pred_pv.csv`
- **Agent C** (this project): dynamic pricing agent + community simulation + evaluation + Streamlit UI

Flow: **Agent A CSV + Agent B CSV -> Agent C -> simulation results and dashboard.**

Agent C reads the two CSV inputs, aligns complete chronological test days shared by
both agents, sets hourly dynamic prices with the saved `PricingAgent` model, and
evaluates dynamic vs flat tariff (peak demand, cost, PV self-consumption, grid
import). Agent B's `y_pred` drives pricing decisions; Agent B's `y_true` is used
for measured evaluation. Agent A and Agent B source code is not included and is
never executed here.

Core modules (`src/part_c/`):
- `pricing_agent.py` - `PricingAgent` (MLPRegressor pricing policy), tariff levels, state building
- `community.py` - `CommunityConfig`, hourly demand shaping, PV per day
- `data_interface.py` - loads and validates Agent A/B CSVs, aligns test days, clear missing-file errors
- `load_profile.py` - typical 24h household demand shape (measured or fallback)
- `pv_forecast.py` - Agent B prediction CSV loader, day x 24 forecast/actual tables
- `simulation.py` - `simulate_day`, `simulate_period`, demand response, KPIs
- `scenario.py` - `run_simulation`, `focus_day_hourly`, `solar_scan`, explanations
- `settings.py` - supported scenario ranges and defaults used by the form

Streamlit app: `app/demo_streamlit.py`.

## Form-based scenario configuration

All inputs are real Streamlit widgets in the sidebar. Values are validated before
the simulation starts.

| Parameter | Control | Supported range | Default |
|---|---|---|---|
| Households | `st.number_input` | 10 to 1000 (integer) | 100 |
| PV units per household | `st.number_input` | 0 to 10 (integer) | 3 |
| Flexible demand (%) | `st.slider` | 0% to 50% | 20% |
| Price sensitivity | `st.slider` | 0.0 to 1.0 | 0.5 |
| Start date | `st.date_input` | inside the compatible evaluation period | 2014-02-21 |
| End date | `st.date_input` | inside the compatible evaluation period, on/after start | 2014-02-27 |
| Simulation objective | `st.selectbox` | compare, peak, cost, pv | compare |
| Solar penetration scan | `st.checkbox` | on/off | off |

The compatible evaluation period is displayed in the sidebar and is derived from
the aligned Agent A and Agent B test days. With the bundled CSV files it is:

**2013-10-28 to 2014-02-27 (123 aligned days).**

Users cannot select dates outside that period. If a selected range contains no
complete aligned evaluation days, the app shows a validation error and does not
run the simulation.

Buttons:
- **Run Simulation** validates every input, builds `CommunityConfig`, and calls the
  existing `run_simulation()`, `focus_day_hourly()` and optional `solar_scan()`.
- **Reset to Defaults** restores the original defaults and clears previous results.

Results are tied to the exact inputs that produced them. If an input changes, the
previous dashboard is hidden until **Run Simulation** is clicked again.

## Results dashboard

After a successful run the dashboard shows:
1. Dynamic vs flat tariff comparison.
2. Peak demand reduction.
3. Community electricity cost comparison.
4. PV self-consumption.
5. Total grid import.
6. Daily peak, daily PV self-use, hourly price, grid import, demand-response and
   hourly-table views.
7. Evaluation period and number of evaluated days.
8. A deterministic analysis summary for the selected objective.

## Required CSV input files

Agent C requires these two files exactly as produced by Agents A and B.
They are included in this repository under `data/processed/`.

`data/processed/pred_consumption.csv` (Agent A contract):
- `day`, `predicted_kwh_per_household`, `is_weekend`, `split`
- (also tolerates `actual_kwh_per_household`, `n_households`, `is_holiday`)

`data/processed/pred_pv.csv` (Agent B contract):
- `timestamp`, `y_pred`, `y_true`, `split`

If a required CSV is missing or invalid, Agent C shows a clear error message and
does not silently generate replacement data. Column names and contents are
preserved byte-for-byte from the source agents.

Pricing model: `models/pricing_agent.joblib` (included). If missing, restore it
or retrain with `python -m src.part_c.pricing_agent`. The saved model is preserved
byte-for-byte; the interface never retrains it.

## Preserved analytical logic

The interface only passes user-selected values to the existing Agent C functions.
The following are intentionally unchanged:
- `PricingAgent` algorithm and saved pricing model.
- Tariff definitions.
- Community simulation calculations.
- Flexible demand shifting algorithm.
- PV self-consumption calculations.
- Baseline comparison methodology.
- Evaluation methodology.
- CSV column names, contents and timestamp alignment.
- Complete-day filtering.

Regression tests in `tests/test_baseline.py` lock the recorded results and the
SHA-256 hashes of both CSV files and the pricing model.

## Repository layout

```
Agent_C_GitHub/
  app/demo_streamlit.py          Streamlit form-based application
  data/processed/                Agent A/B prediction CSVs and evaluation output
  models/pricing_agent.joblib    Saved pricing model (unchanged)
  src/part_c/                    Agent C analytics and settings
  src/evaluate_c.py              Evaluation entry point
  tests/                         Full test suite
  docs/                          Architecture, deployment, test, manifest and extraction reports
  requirements.txt
  README.md
```

## Local installation (Windows)

```powershell
# 1. Extract the project, then open PowerShell in the project folder
cd Agent_C_GitHub

# 2. Create and activate a virtual environment (recommended)
py -m venv .venv
.venv\Scripts\activate

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

No API keys, `.env` file, local model server, or internet connection is required
at runtime. The exact compatible Scikit-learn version (`scikit-learn==1.9.1`) is
pinned because the saved pricing model was trained with it.

## Local execution

From the project root:

```powershell
streamlit run app/demo_streamlit.py
```

The app entry point is `app/demo_streamlit.py`. It loads
`data/processed/pred_consumption.csv`, `data/processed/pred_pv.csv`, and
`models/pricing_agent.joblib`, then runs the Agent C simulation when the user
clicks **Run Simulation**.

Run the complete test suite:

```powershell
pytest -q
```

Run the Agent C evaluation (writes `data/processed/sim_results.csv`):

```powershell
python -m src.evaluate_c
```

## Streamlit Community Cloud deployment

1. Push this project to GitHub (suggested repository `smartgrid-agent-c`).
2. Go to https://streamlit.io/cloud and sign in with your GitHub account.
3. Click "Create a new app" and select:
   - Repository: `<YOUR_USERNAME>/smartgrid-agent-c`
   - Branch: `main`
   - Main file path: `app/demo_streamlit.py`
4. Click Deploy.

The app runs `streamlit run app/demo_streamlit.py` and serves on
`smartgrid-agent-c.streamlit.app` (suggested URL; not claimed or reserved until
you deploy).

Deployment notes:
- Both required CSV inputs and the pricing model are committed, so the app is
  self-contained for the bundled test data.
- No `.env` file, API key, local model server, or paid service is needed.
- The app works on Streamlit Community Cloud without any special secrets.

## Assumptions and limitations

- The hourly demand shape is measured if `data/processed/load_profile.csv`
  exists; otherwise a typical double-peak fallback shape is used
  (`src/part_c/load_profile.py`).
- Agent C is a simulation of dynamic-pricing effects, not a controller of a
  real electricity grid.
- Historical evaluation results are preserved as computed; they are not altered
  to look more favourable.
- Pricing decisions use Agent B's `y_pred`; measured energy KPIs use Agent B's
  `y_true`.
- The form is the only way to configure a scenario. There is no free-text or
  chat-based scenario input.

## Documentation

- `docs/ARCHITECTURE.md` - architecture and module responsibilities.
- `docs/DEPLOYMENT.md` - Windows installation and Streamlit deployment guide.
- `docs/TEST_REPORT.md` - executed test and verification report.
- `docs/FILE_MANIFEST.md` - packaged file manifest and preserved asset hashes.
- `docs/EXTRACTION_REPORT.md` - ZIP build, extraction and re-test report.
