"""
Smoke tests: run with   python -m pytest tests -q     (pip install pytest)

They check that the saved models load, produce sane outputs, and that the
Streamlit app starts and answers both forms without raising an exception.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from streamlit.testing.v1 import AppTest

from src.inference import (
    build_catalog, load_clean_data, load_models, make_price_input,
    predict_price, recommend_cars,
)


def test_price_model_gives_sane_estimate():
    price_model, _, price_info, _ = load_models()
    row = make_price_input({
        "year": 2016, "engine_hp": 184, "cylinders": 4, "doors": 4, "hwy_mpg": 36, "city_mpg": 28,
        "make": "Toyota", "model": "Camry", "fuel_type": "regular unleaded",
        "transmission": "AUTOMATIC", "drive": "front wheel drive", "size": "Midsize", "style": "Sedan",
    })
    estimate, low, high = predict_price(price_model, row, price_info["interval"])
    assert 10_000 < estimate < 60_000
    assert low <= estimate <= high


def test_recommender_returns_ranked_cars():
    _, rec_model, _, _ = load_models()
    catalog = build_catalog(load_clean_data())
    wish = ({
        "msrp": 30_000, "year": 2016, "doors": 4, "cylinders": 4, "engine_hp": 180,
        "fuel_type": "regular unleaded", "transmission": "AUTOMATIC",
        "drive": "front wheel drive", "size": "Midsize", "style": "Sedan",
    })
    out = recommend_cars(rec_model, wish, catalog, top_k=5)
    assert len(out) == 5
    assert out["match"].is_monotonic_decreasing
    assert np.isclose(out["match"].sum(), out["match"].sum())      # no NaN
    assert out["msrp_median"].notna().all()


def test_app_runs_and_forms_work():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    # click both submit buttons (forms are in the first two tabs)
    for button in at.button:
        button.click()
    at.run()
    assert not at.exception
