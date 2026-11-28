# Test Report

Date: 2026-11-28
Project: Agent C - Dynamic Electricity Pricing & Community Energy Simulation

## Environment

- Windows (win32), PowerShell 5.1
- Python 3.12.10
- numpy 2.5.5
- pandas 3.1.1
- scikit-learn 1.9.1
- joblib 1.6.0
- streamlit 1.67.0
- altair 6.3.0

## Automated test suite

Command:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Result:

```
..............................................                           [100%]
46 passed in 15.05s
```

No failures, errors, skips, xfails or warnings were reported.

### Tests by file

| File | Tests | Covers |
|---|---:|---|
| `tests/test_app_interface.py` | 12 | AppTest form defaults, selected-value run, stale-result hiding, reset, date validation, missing CSV errors, no natural-language/LLM interface, imports |
| `tests/test_baseline.py` | 5 | Asset SHA-256 hashes, CSV alignment, saved model bounds, full-period and last-7-day regression values |
| `tests/test_data_interface.py` | 16 | Agent A/B CSV validation, complete-day alignment, exact values, period selection |
| `tests/test_pricing.py` | 3 | Teacher price bounds/monotonicity, demand-response energy conservation, learned peak reduction |
| `tests/test_pv_forecast.py` | 1 | Complete test days and non-negative PV forecasts |
| `tests/test_scenario.py` | 6 | Multi-day simulation, metrics, focus-day hourly table, solar scan, explanations, empty period rejection |
| `tests/test_settings.py` | 3 | Form defaults and ranges match the existing community configuration |
| **Total** | **46** | |

The original suite included tests for the removed natural-language command and
LLM modules. Those modules no longer exist, so their tests were removed with
them. All remaining non-LLM tests were preserved and pass.

### Form interface checks executed by `AppTest`

- App starts with no exception.
- Defaults are households 100, PV 3, flexible demand 20%, sensitivity 0.5.
- Default dates are 2014-02-21 to 2014-02-27.
- Default objective is "compare".
- No metrics are shown before the first run.
- Clicking **Run Simulation** with 250 households, 5 PV, 35% flexible demand,
  sensitivity 0.7 and 2014-02-14 to 2014-02-27 shows:
  - peak reduction 26.5%
  - community cost GBP 7189.89
  - total grid import 29040.3 kWh
- Changing an input hides stale results until the simulation is run again.
- **Reset to Defaults** restores defaults and clears results.
- A start date after the end date is rejected.
- A date range with no aligned days is rejected.
- Missing CSV files produce a clear error.
- The app source contains no `st.text_area`, `st.chat_input`, chat or
  natural-language interface.

## Evaluation comparison

Command:

```powershell
.venv\Scripts\python.exe -m src.evaluate_c
```

Output:

```
Part A source: ...\data\processed\pred_consumption.csv
Part B source: ...\data\processed\pred_pv.csv
Profile: fallback
Aligned test days: 123 (2013-10-28 -> 2014-02-27)
Agent A test days: 164; Agent B complete test days: 123; excluded A test days without B data: 41
Pricing decisions use Agent B y_pred; evaluation uses Agent B y_true.

Part C evaluation results:
 PV units/household  peak cut % (B forecast)  peak cut % (perfect PV)  cost change %  PV self-use pts
                0.0                    11.17                    11.17          -7.71             0.00
                3.0                    11.87                    11.88          -8.52             0.39
                6.0                    12.12                    12.12          -8.80             2.54
               10.0                    12.26                    12.29          -8.93             3.49
```

This matches the pre-change baseline exactly. The evaluation wrote
`data/processed/sim_results.csv`.

Default full-period regression values also match the recorded baseline:
n_days 123; flat peak 88.0610350602 kW; dynamic peak 77.6142187179 kW; peak
reduction 11.8735577392%; flat cost GBP 35502.3187768389; dynamic cost GBP
32476.762377588; cost change -8.5221374363%; flat grid import 128588.9090470355
kWh; dynamic grid import 128477.0967792399 kWh; flat PV self-use 99.0299574755%;
dynamic PV self-use 99.4181590084%; PV self-use delta 0.3882015329 percentage
points; Agent B forecast MAE 0.0034733778441231504 kWh.

## Preserved asset hashes

SHA-256 values after all changes:

| Asset | SHA-256 |
|---|---|
| `data/processed/pred_consumption.csv` | `F5ACDB50A0B89919655F9CB769B39CF3D5DE43EE1FF14FBE8C31040D09C236E9` |
| `data/processed/pred_pv.csv` | `F84B39552E74AF89BC9DC4F2E2C8A4B52F4987FC056DE7D3F54F4FC357F39465` |
| `models/pricing_agent.joblib` | `516EFCDD4709B20480DDE51C4506A7BA36CDB34252B43B71BC3ABDFFC26D4B89` |

All three are byte-identical to the pre-change baseline.

## Streamlit startup smoke test

Command: headless Streamlit on port 8507, then HTTP checks.

Result:

```
health_status=200
health_body=ok
page_status=200
page_has_streamlit=True
process_running=True
process_stopped=True
```

The real server started, served the app page, answered the health endpoint and
was stopped cleanly.

## Reference scan

- `app/` and `src/`: no local or remote AI service client, model-client module,
  scenario-assistant module, command parser, or chat interface.
- `docs/`: no setup or usage instructions for an AI service; mentions are limited
  to statements that these features are absent.
- `README.md`: one explicit statement that Agent C is a standalone, non-LLM,
  form-based application; no setup or usage instructions for an AI service.
- `tests/`: only negative assertions that the removed modules and widgets are
  absent.
- `.env.example` does not exist.
- Active application code contains no `st.text_area` or `st.chat_input`.
