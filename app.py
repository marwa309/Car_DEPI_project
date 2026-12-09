"""
Smart Cars - Streamlit app
=======================
Two tools in one page:
  1) Find my car     -> classification model (RandomForestClassifier)
  2) Price estimator -> regression model (ExtraTreesRegressor, log target)

Run it from the project root:   streamlit run app.py
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import MARKET_TAGS
from src.inference import (
    build_catalog, load_clean_data, load_models, make_price_input,
    predict_price, recommend_cars,
)

# --------------------------------------------------------------------------
# Page setup + calm colour palette
# --------------------------------------------------------------------------
st.set_page_config(page_title="Smart Cars - find your car, know its price",
                   page_icon="🚗", layout="wide")

DEEP = "#354F52"      # dark sage (titles)
SAGE = "#52796F"      # main colour
SOFT = "#84A98C"      # light sage
MINT = "#CAD2C5"      # very light sage
SAND = "#E9C46A"      # warm accent
CLAY = "#E76F51"      # rarely used accent

st.markdown(f"""
<style>
  .block-container {{ padding-top: 2rem; max-width: 1150px; }}
  .hero {{
      background: linear-gradient(120deg, {SAGE} 0%, {SOFT} 100%);
      border-radius: 22px; padding: 28px 34px; color: white; margin-bottom: 18px;
      box-shadow: 0 6px 18px rgba(53,79,82,.18);
  }}
  .hero h1 {{ margin: 0; font-size: 2.1rem; color: white; }}
  .hero p  {{ margin: 6px 0 0 0; font-size: 1.05rem; opacity: .95; }}
  div[data-testid="stForm"] {{
      background: white; border: 1px solid {MINT}; border-radius: 18px; padding: 18px 20px;
  }}
  .rank {{
      width: 42px; height: 42px; border-radius: 50%; background: {SAGE}; color: white;
      display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 1.1rem;
  }}
  .car-title {{ font-size: 1.25rem; font-weight: 700; color: {DEEP}; margin: 0; }}
  .chip {{
      display: inline-block; background: {MINT}; color: {DEEP}; border-radius: 999px;
      padding: 2px 11px; font-size: .78rem; margin: 4px 6px 0 0;
  }}
  .price-card {{
      background: white; border: 1px solid {MINT}; border-left: 8px solid {SAGE};
      border-radius: 18px; padding: 22px 26px; box-shadow: 0 4px 14px rgba(53,79,82,.08);
  }}
  .price-label {{ color: {SAGE}; font-weight: 600; letter-spacing: .04em; font-size: .85rem; }}
  .price-big {{ font-size: 2.8rem; font-weight: 800; color: {DEEP}; line-height: 1.1; }}
  .range-wrap {{ position: relative; height: 12px; background: {MINT}; border-radius: 99px; margin: 22px 0 6px 0; }}
  .range-fill {{ position: absolute; height: 12px; background: {SOFT}; border-radius: 99px; }}
  .range-dot  {{ position: absolute; top: -4px; width: 20px; height: 20px; background: {SAGE};
                 border: 3px solid white; border-radius: 50%; box-shadow: 0 1px 5px rgba(0,0,0,.25); }}
  .muted {{ color: #6b7b7f; font-size: .88rem; }}
  .note  {{ background: #FBF3DC; border-radius: 12px; padding: 10px 14px; color: #6d5a1f; font-size: .88rem; }}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Loading (cached, so the files are read only once)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the models...")
def get_models():
    return load_models()


@st.cache_data(show_spinner=False)
def get_data():
    df = load_clean_data()
    return df, build_catalog(df)


price_model, rec_model, price_info, rec_info = get_models()
df, catalog = get_data()


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def usd(x) -> str:
    return f"${x:,.0f}"


def pretty(text: str) -> str:
    """'AUTOMATED_MANUAL' -> 'Automated manual',  'front wheel drive' -> 'Front wheel drive'"""
    return str(text).replace("_", " ").capitalize()


def index_of(options, value, fallback=0):
    return list(options).index(value) if value in list(options) else fallback


def cyl_label(c) -> str:
    return "0 (electric / rotary)" if int(c) == 0 else str(int(c))


# Option lists come from the data, most frequent first, so the form always matches the models
OPT = {
    "fuel_type": df["fuel_type"].value_counts().index.tolist(),
    "transmission": df["transmission"].value_counts().index.tolist(),
    "drive": df["drive"].value_counts().index.tolist(),
    "size": df["size"].value_counts().index.tolist(),
    "style": df["style"].value_counts().index.tolist(),
    "cylinders": sorted(df["cylinders"].unique().tolist()),
    "doors": sorted(df["doors"].unique().tolist()),
}
YEAR_MIN, YEAR_MAX = int(df["year"].min()), int(df["year"].max())


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🚗 Smart Cars")
    st.caption("Two small AI models, one friendly page.")
    st.markdown("**How to use it**")
    st.markdown("1. **Find my car** - describe the car you want, get 5 matches.\n"
                "2. **Price estimator** - describe a car, get a fair price.\n"
                "3. **Insights** - explore the data behind the models.")
    st.divider()
    st.markdown("**Model quality** (on unseen cars)")
    st.metric("Right car in top-5 suggestions",
              f"{rec_info['metrics_test']['top5_accuracy']:.1%}")
    st.metric("Typical price error",
              f"{price_info['metrics_test']['median_ape_pct']:.1f}%")
    st.divider()
    st.caption(f"Data: {len(df):,} US-market cars, model years {YEAR_MIN}-{YEAR_MAX}. "
               "Prices are **MSRP in USD** (list price of a new car).")

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown("""
<div class="hero">
  <h1>🚗 Smart Cars</h1>
  <p>Describe the car you have in mind. We suggest cars that fit - and tell you what it should cost.</p>
</div>
""", unsafe_allow_html=True)

tab_rec, tab_price, tab_insights = st.tabs(["🔎 Find my car", "💰 Price estimator", "📊 Insights"])


# ==========================================================================
# TAB 1 - Recommender (classification)
# ==========================================================================
with tab_rec:
    st.subheader("What are you looking for?")
    st.caption("Fill in the specs you care about - the model scores every car and shows the best matches.")

    with st.form("rec_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            target_price = st.number_input("Target price (USD)", min_value=5_000, max_value=1_000_000,
                                           value=30_000, step=1_000)
            year = st.slider("Model year", YEAR_MIN, YEAR_MAX, 2016)
            hp = st.slider("Engine power (HP)", 60, 700, 220, step=5)
        with c2:
            style = st.selectbox("Body style", OPT["style"], index=index_of(OPT["style"], "Sedan"))
            size = st.selectbox("Vehicle size", OPT["size"], index=index_of(OPT["size"], "Midsize"),
                                format_func=pretty)
            cylinders = st.selectbox("Cylinders", OPT["cylinders"], index=index_of(OPT["cylinders"], 4),
                                     format_func=cyl_label)
        with c3:
            fuel = st.selectbox("Fuel type", OPT["fuel_type"],
                                index=index_of(OPT["fuel_type"], "regular unleaded"), format_func=pretty)
            transmission = st.selectbox("Transmission", OPT["transmission"],
                                        index=index_of(OPT["transmission"], "AUTOMATIC"), format_func=pretty)
            drive = st.selectbox("Drive", OPT["drive"], index=0, format_func=pretty)
        doors = st.radio("Doors", OPT["doors"], index=index_of(OPT["doors"], 4), horizontal=True)
        f1, f2 = st.columns(2)
        flexibility = f1.select_slider(
            "How flexible are you about price and power?", options=["strict", "balanced", "flexible"],
            value="balanced", format_func=str.capitalize,
            help="Strict uses your exact numbers. Balanced/Flexible also consider cars a little "
                 "above or below your price and power.")
        top_k = f2.slider("How many suggestions?", 3, 10, 5)
        go_rec = st.form_submit_button("Find matching cars", type="primary")

    if go_rec:
        wish = {
            "msrp": target_price, "year": year, "doors": doors, "cylinders": cylinders,
            "engine_hp": hp, "fuel_type": fuel, "transmission": transmission,
            "drive": drive, "size": size, "style": style,
        }
        st.session_state["rec_result"] = {
            "table": recommend_cars(rec_model, wish, catalog, top_k=top_k, flexibility=flexibility),
            "target": target_price,
        }

    result = st.session_state.get("rec_result")
    if result:
        table, target = result["table"], result["target"]
        st.markdown("#### Your best matches")
        for rank, r in enumerate(table.itertuples(), start=1):
            with st.container(border=True):
                col_rank, col_main, col_price = st.columns([0.6, 3.4, 2.4])
                col_rank.markdown(f'<div class="rank">{rank}</div>', unsafe_allow_html=True)
                chips = [f"{int(r.year_min)}-{int(r.year_max)}", r.style, pretty(r.drive),
                         pretty(r.fuel_type), f"{int(r.engine_hp)} HP"]
                chips_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
                col_main.markdown(f'<p class="car-title">{r.car}</p>{chips_html}', unsafe_allow_html=True)
                col_main.progress(float(min(max(r.match, 0.0), 1.0)), text=f"Match score {r.match:.0%}")
                diff = (r.msrp_median / target - 1) * 100
                col_price.markdown(
                    f"**Typical price** {usd(r.msrp_median)}  \n"
                    f'<span class="muted">range {usd(r.msrp_min)} - {usd(r.msrp_max)}<br>'
                    f"{abs(diff):.0f}% {'above' if diff > 0 else 'below'} your target</span>",
                    unsafe_allow_html=True)

        chart = (alt.Chart(table).mark_bar(color=SAGE, cornerRadiusEnd=6)
                 .encode(x=alt.X("match:Q", title="Match score", axis=alt.Axis(format="%")),
                         y=alt.Y("car:N", sort="-x", title=None),
                         tooltip=["car", alt.Tooltip("match:Q", format=".1%")])
                 .properties(height=36 * len(table) + 30))
        st.altair_chart(chart)
        st.caption("Match score = the share of the model's decision trees that vote for that car. "
                   "Read it as a ranking, not as an exact probability. Cars on the list are ordered from best to weaker match.")


# ==========================================================================
# TAB 2 - Price estimator (regression)
# ==========================================================================
with tab_price:
    st.subheader("What should this car cost?")
    st.caption("Pick the car first (the form below fills itself with its typical specs), then adjust anything you like.")

    # Brand and model live OUTSIDE the form so the model list can react to the brand
    b1, b2 = st.columns(2)
    makes = sorted(catalog["make"].unique())
    make = b1.selectbox("Brand", makes, index=index_of(makes, "Toyota"))
    models_of_make = catalog.loc[catalog["make"] == make, "model"].tolist()
    model_name = b2.selectbox("Model", models_of_make, index=index_of(models_of_make, "Camry"),
                              key=f"model_{make}")
    car = catalog[(catalog["make"] == make) & (catalog["model"] == model_name)].iloc[0]
    k = f"{make}|{model_name}"          # changing the car changes the widget keys -> defaults refresh

    with st.form("price_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            p_year = st.slider("Model year", YEAR_MIN, YEAR_MAX, int(car["year_max"]), key=f"year_{k}")
            p_hp = st.number_input("Engine power (HP)", 40, 1100, int(car["engine_hp"]), step=5, key=f"hp_{k}")
            p_cyl = st.selectbox("Cylinders", OPT["cylinders"], index=index_of(OPT["cylinders"], int(car["cylinders"])),
                                 format_func=cyl_label, key=f"cyl_{k}")
        with c2:
            p_fuel = st.selectbox("Fuel type", OPT["fuel_type"], index=index_of(OPT["fuel_type"], car["fuel_type"]),
                                  format_func=pretty, key=f"fuel_{k}")
            p_trans = st.selectbox("Transmission", OPT["transmission"],
                                   index=index_of(OPT["transmission"], car["transmission"]),
                                   format_func=pretty, key=f"trans_{k}")
            p_drive = st.selectbox("Drive", OPT["drive"], index=index_of(OPT["drive"], car["drive"]),
                                   format_func=pretty, key=f"drive_{k}")
        with c3:
            p_style = st.selectbox("Body style", OPT["style"], index=index_of(OPT["style"], car["style"]),
                                   key=f"style_{k}")
            p_size = st.selectbox("Vehicle size", OPT["size"], index=index_of(OPT["size"], car["size"]),
                                  format_func=pretty, key=f"size_{k}")
            p_doors = st.selectbox("Doors", OPT["doors"], index=index_of(OPT["doors"], int(car["doors"])),
                                   key=f"doors_{k}")
        m1, m2 = st.columns(2)
        p_hwy = m1.number_input("Highway MPG", 8, 120, int(car["hwy_mpg"]), key=f"hwy_{k}")
        p_city = m2.number_input("City MPG", 5, 140, int(car["city_mpg"]), key=f"city_{k}")
        p_tags = st.multiselect("Market segments (optional)", MARKET_TAGS,
                                default=list(car["market_tags"]), key=f"tags_{k}",
                                help="Tags like Luxury or Performance strongly influence the price.")
        go_price = st.form_submit_button("Estimate the price", type="primary")

    if go_price:
        row = make_price_input({
            "year": p_year, "engine_hp": p_hp, "cylinders": p_cyl, "doors": p_doors,
            "hwy_mpg": p_hwy, "city_mpg": p_city, "make": make, "model": model_name,
            "fuel_type": p_fuel, "transmission": p_trans, "drive": p_drive,
            "size": p_size, "style": p_style,
        }, market_tags=p_tags)
        estimate, low, high = predict_price(price_model, row, price_info["interval"])
        st.session_state["price_result"] = {
            "car": f"{make} {model_name}", "year": p_year, "estimate": estimate, "low": low, "high": high,
            "typ_med": float(car["msrp_median"]), "typ_min": float(car["msrp_min"]),
            "typ_max": float(car["msrp_max"]),
        }

    res = st.session_state.get("price_result")
    if res:
        span = max(res["high"] - res["low"], 1.0)
        pad = span * 0.25
        axis_lo, axis_hi = max(res["low"] - pad, 0), res["high"] + pad
        pos = lambda v: (v - axis_lo) / (axis_hi - axis_lo) * 100
        diff = (res["estimate"] / res["typ_med"] - 1) * 100

        left, right = st.columns([3, 2])
        with left:
            st.markdown(f"""
<div class="price-card">
  <div class="price-label">ESTIMATED PRICE · {res['car'].upper()} {res['year']}</div>
  <div class="price-big">{usd(res['estimate'])}</div>
  <div class="range-wrap">
    <div class="range-fill" style="left:{pos(res['low']):.1f}%; width:{pos(res['high']) - pos(res['low']):.1f}%;"></div>
    <div class="range-dot" style="left:calc({pos(res['estimate']):.1f}% - 10px);"></div>
  </div>
  <div style="display:flex; justify-content:space-between;" class="muted">
    <span>{usd(res['low'])}</span><span>likely range</span><span>{usd(res['high'])}</span>
  </div>
</div>
""", unsafe_allow_html=True)
        with right:
            st.metric("Typical price of this model in the data", usd(res["typ_med"]),
                      delta=f"{diff:+.0f}% your configuration", delta_color="off")
            st.caption(f"All versions in the data range from {usd(res['typ_min'])} to {usd(res['typ_max'])}.")

        st.markdown(
            '<div class="note">ℹ️ This is the estimated <b>MSRP in USD</b> (list price of a new car, US market). '
            "The likely range is where about 8 out of 10 real prices fell in our tests - it is a guide, not a guarantee.</div>",
            unsafe_allow_html=True)


# ==========================================================================
# TAB 3 - Insights
# ==========================================================================
with tab_insights:
    st.subheader("The data behind the models")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Cars in the data", f"{len(df):,}")
    k2.metric("Different models", f"{df['car'].nunique():,}")
    k3.metric("Brands", df["make"].nunique())
    k4.metric("Model years", f"{YEAR_MIN}-{YEAR_MAX}")

    left, right = st.columns(2)
    top = (df.groupby("make")["msrp"].median().sort_values(ascending=False).head(15).reset_index())
    left.markdown("**Most expensive brands (median price)**")
    left.altair_chart(
        alt.Chart(top).mark_bar(color=SAGE, cornerRadiusEnd=5)
        .encode(x=alt.X("msrp:Q", title="median MSRP (USD)"), y=alt.Y("make:N", sort="-x", title=None),
                tooltip=["make", alt.Tooltip("msrp:Q", format=",.0f")]).properties(height=380))

    by_year = df.groupby("year")["msrp"].median().reset_index()
    right.markdown("**Median price by model year**")
    right.altair_chart(
        alt.Chart(by_year).mark_line(color=SAGE, point=alt.OverlayMarkDef(color=SAGE), strokeWidth=3)
        .encode(x=alt.X("year:O", title="model year"), y=alt.Y("msrp:Q", title="median MSRP (USD)"),
                tooltip=["year", alt.Tooltip("msrp:Q", format=",.0f")]).properties(height=380))

    st.markdown("**Price vs engine power** (log price axis)")
    sample = df.sample(min(len(df), 3000), random_state=1)
    st.altair_chart(
        alt.Chart(sample).mark_circle(opacity=0.55, size=38)
        .encode(x=alt.X("engine_hp:Q", title="engine power (HP)"),
                y=alt.Y("msrp:Q", scale=alt.Scale(type="log"), title="MSRP (USD, log scale)"),
                color=alt.Color("size:N", scale=alt.Scale(range=[SAGE, SAND, CLAY]), title="size"),
                tooltip=["car", "year", "engine_hp", alt.Tooltip("msrp:Q", format=",.0f")]).properties(height=380))

    with st.expander("How do the two models work?"):
        st.markdown(f"""
**🔎 Find my car - `{rec_info['algorithm']}`** ({rec_info['n_estimators']} trees, {rec_info['n_car_classes']} cars).
Every real car is a class. The forest learns which specs and prices belong to which car, then scores all cars for your input.
Test results: the right car is the **#1** suggestion {rec_info['metrics_test']['top1_accuracy']:.0%} of the time,
in the top **3** {rec_info['metrics_test']['top3_accuracy']:.0%} and in the top **5** {rec_info['metrics_test']['top5_accuracy']:.1%}.

**💰 Price estimator - `{price_info['algorithm']}`** ({price_info['n_estimators']} trees).
It learns `log(price)` from the specs, so mistakes are measured in percent, not dollars.
Typical error on unseen cars: **{price_info['metrics_test']['median_ape_pct']:.1f}%** (median), about
**{usd(price_info['metrics_test']['mae_usd'])}** on average (luxury cars pull the average up).
""")
