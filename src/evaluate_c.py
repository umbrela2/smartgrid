"""Final Agent C evaluation from the exported Agent A and Agent B prediction CSVs.

Run from the project root:

    python -m src.evaluate_c

Only complete chronological test days shared by both agents are used. Agent B's
forecast (y_pred) drives pricing; Agent B's measured values (y_true) are used for
evaluation. Results are written to data/processed/sim_results.csv.
"""
from __future__ import annotations

import pandas as pd

from .part_c.community import CommunityConfig
from .part_c.data_interface import AgentDataError, load_aligned_inputs
from .part_c.load_profile import get_profile
from .part_c.pricing_agent import PricingAgent
from .part_c.scenario import solar_scan
from .utils import MODELS, ROOT


def main():
    try:
        inputs = load_aligned_inputs()
    except AgentDataError as exc:
        raise SystemExit(str(exc)) from exc

    model_path = MODELS / "pricing_agent.joblib"
    if not model_path.exists():
        raise SystemExit(
            f"Pricing model not found: {model_path}\n"
            "Restore models/pricing_agent.joblib or run `python -m src.part_c.pricing_agent`."
        )

    agent = PricingAgent.load(model_path)
    profile, profile_source = get_profile()
    config = CommunityConfig()

    result = solar_scan(inputs, agent, profile, config, levels=(0, 3, 6, 10))
    output = pd.DataFrame(
        {
            "PV units/household": result["pv_units_per_household"],
            "peak cut % (B forecast)": result["peak_reduction_pct"],
            "peak cut % (perfect PV)": result["oracle_peak_reduction_pct"],
            "cost change %": result["cost_change_pct"],
            "PV self-use pts": result["pv_self_use_delta_pct"],
        }
    ).round(2)

    print(f"Part A source: {inputs.a_path}")
    print(f"Part B source: {inputs.b_path}")
    print(f"Profile: {profile_source}")
    print(f"Aligned test days: {inputs.n_days} ({inputs.days[0].date()} -> {inputs.days[-1].date()})")
    print(
        f"Agent A test days: {inputs.a_test_days}; Agent B complete test days: "
        f"{inputs.b_complete_test_days}; excluded A test days without B data: "
        f"{inputs.a_excluded_test_days}"
    )
    print("Pricing decisions use Agent B y_pred; evaluation uses Agent B y_true.")
    print("\nPart C evaluation results:")
    print(output.to_string(index=False))

    output_path = ROOT / "data" / "processed" / "sim_results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
