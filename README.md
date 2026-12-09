# 🚗 Smart Cars — Car Recommender + Price Estimator

A small, deployable ML project built on the *Car Features and MSRP* dataset (US market, model years 1994-2017 after cleaning).

| Tool | Question it answers | Model |
|---|---|---|
| 🔎 **Find my car** | "I want a 4-door, 280 HP SUV around $32k — which cars fit?" | `RandomForestClassifier` (classification, 1 class = 1 car) |
| 💰 **Price estimator** | "What should a 2016 Toyota Camry with these specs cost?" | `ExtraTreesRegressor` on `log(price)` (regression) |

Both models are saved as complete scikit-learn **Pipelines** (preprocessing + model), so the app only passes raw values.

---

## Project structure

```
car-ai-project/
├── app.py                          # Streamlit UI (run this)
├── requirements.txt                # what the app needs (also used by hosting services)
├── requirements-notebooks.txt      # extra packages to re-run the notebooks
├── .streamlit/config.toml          # calm green theme
├── data/
│   ├── raw/data.csv                # original dataset
│   └── processed/cars_clean.csv    # output of notebook 01
├── notebooks/
│   ├── 01_cleaning_and_eda.ipynb                 # cleaning + visualization
│   ├── 02_price_regression.ipynb                 # split, preprocessing, regression, save model
│   └── 03_car_recommender_classification.ipynb   # split, preprocessing, classification, save model
├── src/
│   ├── config.py                   # paths + feature lists shared by notebooks and app
│   └── inference.py                # prediction helpers used by the app
├── models/                         # saved pipelines (.joblib) + metrics (.json)
├── reports/figures/                # every chart, as PNG (for the project report)
└── tests/test_smoke.py             # checks that models load and the app runs
```

## Run it locally

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

To re-run the notebooks (they regenerate `data/processed/` and `models/`), install `requirements-notebooks.txt`
and run them **in order**: 01 → 02 → 03.

> ⚠️ A `.joblib` model must be loaded with the **same scikit-learn version** it was saved with
> (`scikit-learn==1.9.1` here). If you install a different version, re-run notebooks 02 and 03 first.

## Deploy (Streamlit Community Cloud — free)

1. Push the whole folder to a **GitHub** repository (the `models/` folder is small enough — a few MB).
2. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app**.
3. Choose the repo, branch `main`, main file path `app.py`, then **Deploy**.
4. Streamlit installs `requirements.txt` automatically. Done.

Other options: Hugging Face Spaces (SDK: Streamlit), Render, or any server with `streamlit run app.py --server.port 8501`.

## Key modeling decisions (good material for the documentation)

* **Cleaning:** removed 715 duplicate rows and 1,356 rows with an unrealistic price (almost all 1990-2000 models cost < $10k, many exactly $2,000 — a different price scale); fixed a `hwy_mpg = 354` typo;
  filled missing values from the most similar cars (same model/year) instead of a global median.
* **Honest evaluation:** many rows have identical specs and different prices. A random split lets near-twins leak into the test set,
  so the regression uses `GroupShuffleSplit` (identical-spec rows stay together).
* **Log target for price:** price is extremely right-skewed; learning `log(price)` makes the model care about relative error.
* **Flexible recommendations:** the app averages the scores of 60 slightly different versions of the wish (price ±5 %, power ±3 %), because nobody means exactly $32,000.
* **Deployable recommender:** a Random Forest stores one probability per class per node, so memory grows with the number of cars.
  We keep cars with ≥ 10 rows and use 50 trees: almost the same top-5 accuracy at a fraction of the size.
* **Likely price range:** built from the model's real errors on unseen cars (10th-90th percentile of actual/predicted). The first idea, the spread of the trees, covered only 29 % of real prices, so we replaced it (about 78 % coverage in validation).

## Limitations (say them in the presentation!)

* Prices are **US MSRP in USD** (list price of a *new* car, 1994-2017). They are **not** used-car or Egyptian-market prices.
* Super-luxury cars (> $300k) are rare, so the price error in dollars is much larger there.
* The recommender can only suggest cars that exist in the dataset (358 models with at least 10 rows).
