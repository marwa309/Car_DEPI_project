"""
Shared configuration for the whole project (notebooks + Streamlit app).

Keeping paths, column names and constants in ONE place means the notebooks
and the app can never disagree about which features the models expect.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths (all relative to the project root, so the project runs anywhere)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "data.csv"
DATA_CLEAN = ROOT / "data" / "processed" / "cars_clean.csv"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"

PRICE_MODEL_PATH = MODELS_DIR / "price_model.joblib"
PRICE_INFO_PATH = MODELS_DIR / "price_model_info.json"
REC_MODEL_PATH = MODELS_DIR / "recommender_model.joblib"
REC_INFO_PATH = MODELS_DIR / "recommender_info.json"

RANDOM_STATE = 42

# --------------------------------------------------------------------------
# Column names: we rename the raw columns to clean snake_case names
# --------------------------------------------------------------------------
RENAME_MAP = {
    "Make": "make",
    "Model": "model",
    "Year": "year",
    "Engine Fuel Type": "fuel_type",
    "Engine HP": "engine_hp",
    "Engine Cylinders": "cylinders",
    "Transmission Type": "transmission",
    "Driven_Wheels": "drive",
    "Number of Doors": "doors",
    "Market Category": "market_category",
    "Vehicle Size": "size",
    "Vehicle Style": "style",
    "highway MPG": "hwy_mpg",
    "city mpg": "city_mpg",
    "Popularity": "popularity",
    "MSRP": "msrp",
}

# Market Category holds several comma-separated tags per car
# (e.g. "Luxury,High-Performance"). We turn every tag into a 0/1 column.
MARKET_TAGS = [
    "Crossover", "Diesel", "Exotic", "Factory Tuner", "Flex Fuel",
    "Hatchback", "High-Performance", "Hybrid", "Luxury", "Performance",
]


def market_col(tag: str) -> str:
    """'High-Performance' -> 'mkt_High_Performance'"""
    return "mkt_" + tag.replace("-", "_").replace(" ", "_")


MARKET_COLS = [market_col(t) for t in MARKET_TAGS]

# --------------------------------------------------------------------------
# Feature lists for the two models
# --------------------------------------------------------------------------
# 1) Regression: "what is the price of a car with these specs?"
#    (popularity is NOT used: it is a per-brand constant the user cannot know)
PRICE_NUM = ["year", "engine_hp", "cylinders", "doors", "hwy_mpg", "city_mpg"]
PRICE_CAT = ["make", "model", "fuel_type", "transmission", "drive", "size", "style"]
PRICE_FEATURES = PRICE_NUM + PRICE_CAT + MARKET_COLS
PRICE_TARGET = "msrp"

# 2) Classification: "which cars match these specs + this target price?"
#    (same feature set the team used in godpls.ipynb)
REC_NUM = ["msrp", "year", "doors", "cylinders", "engine_hp"]
REC_CAT = ["fuel_type", "transmission", "drive", "size", "style"]
REC_FEATURES = REC_NUM + REC_CAT
REC_TARGET = "car"                 # "Make Model", e.g. "Toyota Camry"
MIN_SAMPLES_PER_CAR = 10           # cars with fewer rows are too rare to learn
