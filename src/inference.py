"""
Inference helpers used by the Streamlit app (and tested in the notebooks).

The saved models are complete scikit-learn Pipelines (preprocessing + model),
so the app only has to build a one-row DataFrame with the RAW feature columns.
"""
import json

import joblib
import numpy as np
import pandas as pd

from .config import (
    DATA_CLEAN, MARKET_COLS, MARKET_TAGS, PRICE_FEATURES, PRICE_INFO_PATH,
    PRICE_MODEL_PATH, REC_FEATURES, REC_INFO_PATH, REC_MODEL_PATH, market_col,
)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_clean_data() -> pd.DataFrame:
    """Cleaned dataset produced by notebooks/01_cleaning_and_eda.ipynb."""
    return pd.read_csv(DATA_CLEAN)


def load_models():
    """Load both saved pipelines + their metadata (metrics, parameters...)."""
    price_model = joblib.load(PRICE_MODEL_PATH)
    rec_model = joblib.load(REC_MODEL_PATH)
    price_info = json.loads(PRICE_INFO_PATH.read_text(encoding="utf-8"))
    rec_info = json.loads(REC_INFO_PATH.read_text(encoding="utf-8"))
    return price_model, rec_model, price_info, rec_info


# --------------------------------------------------------------------------
# Catalog: one row per "Make Model" with typical specs and price statistics
# --------------------------------------------------------------------------
def _mode(s: pd.Series):
    return s.mode().iat[0]


def build_catalog(df: pd.DataFrame) -> pd.DataFrame:
    """Summarise the clean data per car. Used for sensible form defaults and
    for the 'typical price' shown next to every recommendation."""
    g = df.groupby(["make", "model"], sort=True)
    cat = g.agg(
        n_rows=("msrp", "size"),
        year_min=("year", "min"),
        year_max=("year", "max"),
        msrp_min=("msrp", "min"),
        msrp_median=("msrp", "median"),
        msrp_max=("msrp", "max"),
        engine_hp=("engine_hp", "median"),
        cylinders=("cylinders", "median"),
        doors=("doors", _mode),
        hwy_mpg=("hwy_mpg", "median"),
        city_mpg=("city_mpg", "median"),
        fuel_type=("fuel_type", _mode),
        transmission=("transmission", _mode),
        drive=("drive", _mode),
        size=("size", _mode),
        style=("style", _mode),
    ).reset_index()
    # Market tags that describe at least half of the rows of this car
    share = g[MARKET_COLS].mean().reset_index(drop=True)
    cat["market_tags"] = [
        [t for t in MARKET_TAGS if share.loc[i, market_col(t)] >= 0.5]
        for i in range(len(cat))
    ]
    cat["car"] = cat["make"] + " " + cat["model"]
    return cat


# --------------------------------------------------------------------------
# Regression: price estimate (+ a likely range from the model's real errors)
# --------------------------------------------------------------------------
def make_price_input(values: dict, market_tags=()) -> pd.DataFrame:
    """Turn the form values into the one-row DataFrame the price model expects."""
    row = dict(values)
    for tag in MARKET_TAGS:
        row[market_col(tag)] = int(tag in market_tags)
    return pd.DataFrame([row])[PRICE_FEATURES]


def predict_price(price_model, X: pd.DataFrame, interval: dict):
    """Return (estimate, low, high) in USD.

    `interval` holds the 10th and 90th percentile of log(actual / predicted) that
    notebook 02 measured on cars the model had never seen. Multiplying the estimate
    by exp() of those two numbers gives a range in which about 8 out of 10 real
    prices fell during testing (a simple, honest "conformal-style" interval).
    """
    estimate = float(price_model.predict(X)[0])
    low = estimate * float(np.exp(interval["log_ratio_low"]))
    high = estimate * float(np.exp(interval["log_ratio_high"]))
    return estimate, min(low, estimate), max(high, estimate)


# --------------------------------------------------------------------------
# Classification: recommend the most suitable cars
# --------------------------------------------------------------------------
REC_FLEXIBILITY = {
    # (price spread, power spread, +/- years): how fuzzy the user's wishes are
    "strict":   (0.00, 0.00, 0),
    "balanced": (0.05, 0.03, 0),
    "flexible": (0.10, 0.06, 1),
}


def make_rec_input(values: dict) -> pd.DataFrame:
    return pd.DataFrame([values])[REC_FEATURES]


def recommend_cars(rec_model, values: dict, catalog: pd.DataFrame, top_k=5,
                   flexibility="balanced", n_samples=60, seed=0):
    """Return the `top_k` most suitable cars with their typical price/specs.

    People never mean "exactly $32,000 and exactly 280 HP". With flexibility
    "balanced"/"flexible" we ask the model about `n_samples` slightly different
    versions of the request (price, power and maybe year wiggle a little) and
    average the scores. "strict" asks the model once with the exact values.
    """
    price_sd, hp_sd, year_jitter = REC_FLEXIBILITY[flexibility]
    base = make_rec_input(values)
    if flexibility == "strict":
        batch = base
    else:
        rng = np.random.default_rng(seed)               # fixed seed -> same answer every time
        batch = pd.concat([base] * n_samples, ignore_index=True)
        batch["msrp"] = values["msrp"] * np.exp(rng.normal(0, price_sd, n_samples))
        batch["engine_hp"] = values["engine_hp"] * np.exp(rng.normal(0, hp_sd, n_samples))
        batch["year"] = values["year"] + rng.integers(-year_jitter, year_jitter + 1, n_samples)
        batch.loc[0, ["msrp", "engine_hp", "year"]] = [values["msrp"], values["engine_hp"], values["year"]]

    proba = rec_model.predict_proba(batch).mean(axis=0)
    order = np.argsort(proba)[::-1][:top_k]
    out = pd.DataFrame({"car": rec_model.classes_[order], "match": proba[order]})
    return out.merge(catalog, on="car", how="left")
