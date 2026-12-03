"""Smoke tests for the Streamlit app.

The engine (computation layer) is tested directly. Every page's render() is then executed against a
small fake `streamlit` module, so import errors, NameErrors and bad calculations are caught even
on a machine without Streamlit installed.
"""
import sys
import types
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FakeSt:
    """Widgets return their default value; everything else is a no-op."""
    def __init__(self): self.sidebar = self
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getattr__(self, name): return lambda *a, **k: None
    def cache_data(self, f=None, **k): return f if f else (lambda g: g)
    cache_resource = cache_data
    def columns(self, spec, **k): return [FakeSt() for _ in range(spec if isinstance(spec, int) else len(spec))]
    def tabs(self, labels): return [FakeSt() for _ in labels]
    def slider(self, label, mn=None, mx=None, value=None, *a, **k): return value if value is not None else mn
    def number_input(self, label, mn=0, mx=None, value=None, *a, **k): return value if value is not None else mn
    def select_slider(self, label, options=(), value=None, **k): return value if value is not None else list(options)[0]
    def selectbox(self, label, options, index=0, **k): return list(options)[index]
    def radio(self, label, options, index=0, **k): return list(options)[index]
    def multiselect(self, label, options, default=None, **k): return list(default) if default is not None else []
    def checkbox(self, label, value=False, **k): return value
    def button(self, *a, **k): return True


def _install_fake():
    fake = types.ModuleType("streamlit")
    inst = FakeSt()
    fake.__getattr__ = lambda n: getattr(inst, n)       # module-level attribute access
    sys.modules["streamlit"] = fake


def test_engine_numbers():
    from app_modules import engine as E
    df = E.load_data()
    assert len(df) == 1000
    r = E.run_gd(df, E.NUMERIC, 0.1, 2000)
    assert r["max_gap"] < 1e-3                                  # gradient descent == normal equation
    assert abs(E.bayes(0.3, 0.9, 0.1) - 0.27 / 0.34) < 1e-9
    c = E.train_classifier(df, "Logistic Regression")
    assert c["accuracy"] > 0.7 and 0.8 < c["macro_auc"] <= 1
    label, p = E.predict_class(c, E.house_row(1500, 3, 2, 10, 5, 7, 1, "Urban", "Furnished"))
    assert label in E.CLASSES and abs(p.sum() - 1) < 1e-9
    models, table, _ = E.train_regressors(df)
    assert table.loc["Multiple Linear Regression", "R2"] > 0.9


def test_every_page_renders():
    _install_fake()
    import importlib
    for m in ["common", "dashboard", "statistics_lab", "probability_lab", "linalg_calculus",
              "regression_lab", "price_prediction", "classification_lab", "data_explorer", "about"]:
        sys.modules.pop(f"app_modules.{m}", None)
    from app_modules import (about, classification_lab, dashboard, data_explorer, linalg_calculus,
                             price_prediction, probability_lab, regression_lab, statistics_lab)
    for page in (dashboard, statistics_lab, probability_lab, linalg_calculus, regression_lab,
                 price_prediction, classification_lab, data_explorer, about):
        page.render()
