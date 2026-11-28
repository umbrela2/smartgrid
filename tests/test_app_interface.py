import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "demo_streamlit.py"
SCENARIO = ROOT / "src" / "part_c" / "scenario.py"

sys.path.insert(0, str(ROOT))
from src.part_c.settings import DEFAULT_SETTINGS  # noqa: E402


def _new_app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(APP), default_timeout=240).run()


def _by_label(elements, label):
    return next(element for element in elements if element.label == label)


def test_app_source_uses_csv_interface_only():
    source = APP.read_text(encoding="utf-8")
    assert "load_aligned_inputs" in source
    assert "data_interface" in source
    assert "run_simulation" in source
    assert "predict_baseline_consumption" not in source
    assert "src.model_regression" not in source
    assert "src.part_a" not in source
    assert "build_dataset" not in source
    assert "load_solar" not in source
    assert "load_daily" not in source
    assert "forecast_tables" not in source
    assert "load_pv_predictions" not in source
    assert "PricingAgent().fit" not in source
    assert "A_PREDICTIONS_CSV" in source
    assert "B_PREDICTIONS_CSV" in source


def test_app_source_has_no_llm_or_natural_language_interface():
    source = APP.read_text(encoding="utf-8").lower()
    for forbidden in ("src.llm", "ollama", "qwen", "ollamaclient", "interpret_request",
                      "scenario_assistant", "st.text_area", "st.chat_input", "ai scenario",
                      "ai analysis", "chat"):
        assert forbidden not in source, f"{forbidden} remains in the app source"


def test_scenario_uses_existing_simulation_period():
    source = SCENARIO.read_text(encoding="utf-8")
    assert "simulate_period(" in source
    assert "simulate_day(" in source


def test_streamlit_app_starts_with_structured_defaults():
    pytest.importorskip("streamlit")
    app = _new_app()
    assert not app.exception
    assert app.error == []

    markdown = "\n".join(item.value for item in app.markdown)
    assert "Smart Grid" in markdown
    assert "Agent C" in markdown and "Dynamic Pricing" in markdown

    numbers = {item.label: item.value for item in app.number_input}
    assert numbers["Households"] == DEFAULT_SETTINGS["n_households"]
    assert numbers["PV units per household"] == int(DEFAULT_SETTINGS["pv_units_per_household"])

    sliders = {item.label: item.value for item in app.slider}
    assert sliders["Flexible demand (%)"] == int(round(DEFAULT_SETTINGS["flex_share"] * 100))
    assert sliders["Price sensitivity"] == DEFAULT_SETTINGS["sensitivity"]

    dates = {item.label: item.value for item in app.date_input}
    assert dates["Start date"] == date(2014, 2, 21)
    assert dates["End date"] == date(2014, 2, 27)

    objectives = {item.label: item.value for item in app.selectbox}
    assert objectives["Objective"] == "compare"

    assert any(button.label == "Run Simulation" for button in app.button)
    assert any(button.label == "Reset to Defaults" for button in app.button)

    assert app.text_area == []
    assert not list(getattr(app, "chat_input", []))

    assert len(app.metric) == 0
    assert any("click Run Simulation" in item.value for item in app.info)
    captions = "\n".join(item.value for item in app.caption)
    assert "Compatible evaluation period: 2013-10-28 to 2014-02-27 (123 aligned days)" in captions


def test_run_simulation_uses_selected_values():
    pytest.importorskip("streamlit")
    app = _new_app()

    _by_label(app.number_input, "Households").set_value(250).run()
    _by_label(app.number_input, "PV units per household").set_value(5).run()
    _by_label(app.slider, "Flexible demand (%)").set_value(35).run()
    _by_label(app.slider, "Price sensitivity").set_value(0.7).run()
    _by_label(app.date_input, "Start date").set_value(date(2014, 2, 14)).run()
    _by_label(app.date_input, "End date").set_value(date(2014, 2, 27)).run()
    _by_label(app.button, "Run Simulation").click().run()

    assert not app.exception
    assert app.error == []
    assert len(app.metric) == 6
    labels = {metric.label: metric.value for metric in app.metric}
    assert labels["Peak demand reduction"] == "26.5%"
    assert labels["Community cost"] == "GBP 7189.89"
    assert labels["Total grid import"] == "29040.3 kWh"

    captions = "\n".join(item.value for item in app.caption)
    assert "14 aligned evaluation days (2014-02-14 to 2014-02-27)" in captions
    assert "250 households" in captions
    assert "5 PV units/household" in captions
    assert "35% flexible demand" in captions
    assert "sensitivity 0.7" in captions


def test_results_are_hidden_when_inputs_change_until_run():
    pytest.importorskip("streamlit")
    app = _new_app()
    _by_label(app.button, "Run Simulation").click().run()
    assert len(app.metric) == 6

    _by_label(app.number_input, "Households").set_value(300).run()
    assert len(app.metric) == 0
    assert any("inputs changed since the last simulation" in item.value for item in app.info)

    _by_label(app.button, "Run Simulation").click().run()
    assert len(app.metric) == 6
    assert any("300 households" in item.value for item in app.caption)


def test_reset_to_defaults_restores_values_and_clears_results():
    pytest.importorskip("streamlit")
    app = _new_app()
    _by_label(app.button, "Run Simulation").click().run()
    _by_label(app.number_input, "Households").set_value(300).run()
    _by_label(app.button, "Reset to Defaults").click().run()

    assert not app.exception
    assert app.error == []
    numbers = {item.label: item.value for item in app.number_input}
    assert numbers["Households"] == DEFAULT_SETTINGS["n_households"]
    assert numbers["PV units per household"] == int(DEFAULT_SETTINGS["pv_units_per_household"])
    sliders = {item.label: item.value for item in app.slider}
    assert sliders["Flexible demand (%)"] == 20
    assert sliders["Price sensitivity"] == 0.5
    dates = {item.label: item.value for item in app.date_input}
    assert dates["Start date"] == date(2014, 2, 21)
    assert dates["End date"] == date(2014, 2, 27)
    assert len(app.metric) == 0
    assert any("Inputs reset to defaults" in item.value for item in app.success)


def test_start_date_after_end_date_is_rejected():
    pytest.importorskip("streamlit")
    app = _new_app()
    _by_label(app.date_input, "Start date").set_value(date(2014, 2, 27)).run()
    _by_label(app.date_input, "End date").set_value(date(2014, 2, 21)).run()
    assert any("End date must be on or after the start date" in item.value for item in app.error)

    _by_label(app.button, "Run Simulation").click().run()
    assert any("Simulation was not run" in item.value for item in app.error)
    assert len(app.metric) == 0


def test_date_range_without_aligned_days_is_rejected(monkeypatch):
    pytest.importorskip("streamlit")
    from dataclasses import replace

    import src.part_c.data_interface as data_interface

    real = data_interface.load_aligned_inputs()
    sparse = replace(
        real,
        consumption=real.consumption.iloc[[0, -1]].reset_index(drop=True),
        pv_forecast=real.pv_forecast.iloc[[0, -1]],
        pv_actual=real.pv_actual.iloc[[0, -1]],
    )
    monkeypatch.setattr(data_interface, "load_aligned_inputs", lambda: sparse)

    app = _new_app()
    _by_label(app.date_input, "Start date").set_value(date(2013, 11, 1)).run()
    _by_label(app.date_input, "End date").set_value(date(2013, 11, 2)).run()
    assert any("No complete aligned evaluation days" in item.value for item in app.error)

    _by_label(app.button, "Run Simulation").click().run()
    assert any("Simulation was not run" in item.value for item in app.error)
    assert len(app.metric) == 0


def test_missing_csv_files_show_clear_error(monkeypatch):
    pytest.importorskip("streamlit")
    import src.part_c.data_interface as data_interface

    missing_a = data_interface.AgentFileStatus(
        agent="A",
        path=Path("missing_pred_consumption.csv"),
        exists=False,
        error="Agent A prediction CSV not found: missing_pred_consumption.csv",
    )
    missing_b = data_interface.AgentFileStatus(
        agent="B",
        path=Path("missing_pred_pv.csv"),
        exists=False,
        error="Agent B prediction CSV not found: missing_pred_pv.csv",
    )
    monkeypatch.setattr(data_interface, "inspect_agent_a", lambda: missing_a)
    monkeypatch.setattr(data_interface, "inspect_agent_b", lambda: missing_b)

    app = _new_app()
    assert not app.exception
    assert any("Agent A prediction CSV not found" in item.value for item in app.error)
    assert any("compatible evaluation period is unavailable" in item.value.lower() for item in app.warning)

    _by_label(app.button, "Run Simulation").click().run()
    assert any("Simulation was not run" in item.value for item in app.error)
    assert len(app.metric) == 0


def test_no_llm_imports_or_runtime_dependencies():
    assert not (ROOT / "src" / "llm").exists()
    assert not (ROOT / ".env.example").exists()
    forbidden = ("ollama", "qwen", "openai", "anthropic", "langchain", "transformers", "torch")
    for folder in ("app", "src"):
        for path in (ROOT / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8").lower()
            for token in forbidden:
                assert token not in text, f"{token} found in {path}"
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for token in forbidden + ("llm",):
        assert token not in requirements
    assert "scikit-learn==1.9.1" in requirements


def test_all_core_modules_import_from_project_root():
    agent_c_modules = [
        "src.community",
        "src.evaluate_c",
        "src.load_profile",
        "src.pricing_agent",
        "src.pv_forecast",
        "src.simulation",
        "src.utils",
        "src.part_c.community",
        "src.part_c.data_interface",
        "src.part_c.load_profile",
        "src.part_c.pricing_agent",
        "src.part_c.pv_forecast",
        "src.part_c.scenario",
        "src.part_c.settings",
        "src.part_c.simulation",
    ]
    removed_modules = [
        "src.llm",
        "src.llm.client",
        "src.llm.config",
        "src.part_c.commands",
    ]
    agent_a_modules = [
        "src.part_a.data_loader",
        "src.part_a.export_predictions",
        "src.part_a.model_regression",
        "src.part_a.preprocessing",
        "src.data_loader",
        "src.model_regression",
        "src.preprocessing",
    ]
    agent_a_check = (
        "import importlib.util\n"
        "missing = []\n"
        "for name in " + repr(agent_a_modules) + ":\n"
        "    try:\n"
        "        spec = importlib.util.find_spec(name)\n"
        "    except ModuleNotFoundError:\n"
        "        spec = None\n"
        "    if spec is None:\n"
        "        missing.append(name)\n"
        "assert len(missing) == " + repr(len(agent_a_modules)) + ", "
        "f\"Agent C must not ship Agent A modules: {missing}\"\n"
        "for name in " + repr(removed_modules) + ":\n"
        "    try:\n"
        "        spec = importlib.util.find_spec(name)\n"
        "    except ModuleNotFoundError:\n"
        "        spec = None\n"
        "    assert spec is None, f\"Removed module still importable: {name}\"\n"
    )
    code_lines = [
        "import sys",
        f"sys.path.insert(0, {str(ROOT)!r})",
        "import py_compile",
        "import " + ", ".join(agent_c_modules),
    ]
    code_lines.extend(agent_a_check.splitlines())
    code_lines.extend(
        [
            f"py_compile.compile({str(APP)!r}, doraise=True)",
            "print('ok')",
        ]
    )
    code = "\n".join(code_lines)
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
