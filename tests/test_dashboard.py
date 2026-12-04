from pathlib import Path
import importlib.util
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"

def test_dashboard_module_imports_without_running_server():
    spec = importlib.util.spec_from_file_location("hippocampal_dashboard", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert len(module.PAGES) == 7
    assert callable(module.main)

def test_all_dashboard_navigation_pages_render():
    app = AppTest.from_file(str(APP), default_timeout=45).run()
    assert not app.exception
    for page in ["Research overview", "Dataset explorer", "Neural simulation",
                 "Pattern separation", "Memory retrieval", "Experiment results",
                 "About and references"]:
        app.sidebar.radio[0].set_value(page)
        app.run()
        assert not app.exception, f"{page}: {app.exception[0].message}"
        assert any(title.value for title in app.title)

def test_dashboard_primary_controls_and_csv_export():
    app = AppTest.from_file(str(APP), default_timeout=90).run()

    def open_page(name):
        app.sidebar.radio[0].set_value(name)
        app.run()
        assert not app.exception

    def click_button(name):
        matches = [button for button in app.button if button.label == name]
        assert matches, f"Missing button: {name}"
        matches[0].click()
        app.run()
        assert not app.exception, app.exception[0].message if app.exception else ""

    open_page("Dataset explorer")
    click_button("Generate synthetic patterns")
    assert "explorer_data" in app.session_state

    open_page("Neural simulation")
    click_button("Train demo models and run inference")

    open_page("Pattern separation")
    click_button("Calculate held-out separation")

    open_page("Memory retrieval")
    click_button("Store sparse codes and retrieve")

    open_page("Experiment results")
    result_csv = ROOT / "outputs" / "results" / "aggregate_results.csv"
    if result_csv.exists():
        assert app.dataframe
        assert app.get("download_button")
    else:
        assert any("No saved experiment" in item.value for item in app.info)
