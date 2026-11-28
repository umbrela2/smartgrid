# Agent C Architecture

## Three-agent architecture

```
Agent A (external)                     Agent B (external)
Consumption forecast                   Solar PV forecast
        |                                      |
        v                                      v
data/processed/pred_consumption.csv    data/processed/pred_pv.csv
        \                                      /
         \                                    /
          v                                  v
                 Agent C (this project)
        data alignment + pricing + simulation
                          |
                          v
          Results dashboard (Streamlit form UI)
```

### Agent A - Consumption Forecast

- Independent external implementation.
- Provides `data/processed/pred_consumption.csv`.
- Agent C only reads the exported CSV. It does not import, re-run, or retrain
  Agent A.

### Agent B - Solar PV Forecast

- Independent external implementation.
- Provides `data/processed/pred_pv.csv`.
- Agent C only reads the exported CSV. It does not import, re-run, or retrain
  Agent B's LSTM.

### Agent C - Dynamic Pricing and Simulation

- Reads the two imported CSV files.
- Aligns complete chronological test days shared by both agents.
- Uses the saved `PricingAgent` model to set hourly dynamic prices.
- Runs the community simulation and compares dynamic pricing with a
  revenue-neutral flat tariff.
- Evaluates peak demand, community cost, PV self-consumption, grid import and
  Agent B forecast quality.
- Serves a structured, form-based Streamlit interface.

## Application layers

### Presentation layer - `app/demo_streamlit.py`

- Header, architecture cards and results dashboard.
- Sidebar form with `st.number_input`, `st.slider`, `st.date_input`,
  `st.selectbox`, `st.checkbox`, and the **Run Simulation** / **Reset to
  Defaults** buttons.
- No free-text scenario input and no chat interface.
- Results are stored in `st.session_state` together with a signature of the
  inputs that produced them. Changing any input hides stale results until the
  simulation is run again.

### Configuration layer - `src/part_c/settings.py`

- Supported ranges and defaults used by the form.
- Mirrors the existing validated ranges:
  - households: 10 to 1000
  - PV units per household: 0 to 10
  - flexible demand: 0% to 50%
  - price sensitivity: 0.0 to 1.0
- No parsing, no natural-language interpretation.

### Data layer - `src/part_c/data_interface.py`, `pv_forecast.py`

- Loads and validates Agent A/B CSV files.
- Rejects missing files, missing columns, non-numeric values, duplicate test
  days/timestamps and unsupported split values.
- Keeps only complete 24-hour test days present in both agents.
- Returns `AlignedInputs`, with `select_period(start, end)` for date filtering.

### Analytics layer - `src/part_c/`

- `pricing_agent.py`: `PricingAgent` (StandardScaler + MLPRegressor), tariff
  levels, state construction and teacher price rule.
- `community.py`: `CommunityConfig`, hourly demand shape, PV tables.
- `simulation.py`: `simulate_day`, `simulate_period`, demand response and KPIs.
- `scenario.py`: `run_simulation`, `focus_day_hourly`, `solar_scan`, and
  deterministic explanations.
- `load_profile.py`: measured or fallback hourly demand shape.
- `evaluate_c.py`: final evaluation entry point.

## Simulation flow

1. The user sets the community parameters, simulation period and objective in
   the sidebar.
2. **Run Simulation** validates the inputs, the dates, the CSV files and the
   pricing model.
3. `AlignedInputs.select_period(start, end)` selects the aligned evaluation
   days.
4. `run_simulation()` calls the existing `simulate_period()` for every selected
   day.
5. `focus_day_hourly()` calls the existing `simulate_day()` for the last
   selected day.
6. If requested, `solar_scan()` repeats the simulation at the configured PV
   levels.
7. The dashboard displays metrics, comparison tables, charts and the
   deterministic analysis summary.

## Preserved behaviour

The form only passes user-selected values to the existing Agent C functions.
The following are unchanged:
- `PricingAgent` algorithm and the saved `models/pricing_agent.joblib`.
- Tariff definitions (`Low`, `Normal`, `High`).
- Community simulation calculations.
- Flexible demand shifting.
- PV self-consumption calculations.
- Baseline comparison methodology.
- Evaluation methodology.
- CSV column names, contents and timestamp alignment.
- Complete-day filtering.

## Failure behaviour

- Missing or invalid Agent A/B CSV: clear error, no fallback data.
- Missing pricing model: clear error, no retraining.
- Invalid date range or no aligned days: validation error, simulation blocked.
- Invalid input values: validation error, simulation blocked.
- Changed inputs after a run: previous results hidden until re-run.
