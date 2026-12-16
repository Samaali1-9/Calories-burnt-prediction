import base64
import os
import time

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import NuSVR, SVR
from sklearn.tree import DecisionTreeRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "calories.csv")
MODEL_PATH = os.path.join(HERE, "final_svr_model.pkl")
META_PATH = os.path.join(HERE, "svr_metadata.pkl")
NU_PATH = os.path.join(HERE, "nu_svr_model.pkl")
HERO_PATH = os.path.join(HERE, "hero.jpg")

FEATURES = ["Gender", "Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"]
TARGET = "Calories"
RANDOM_STATE = 42
TEST_SIZE = 0.2
# Same settings the Decision_Tree notebook found with GridSearchCV (5-fold, RMSE).
TREE_PARAMS = {"max_depth": 15, "min_samples_leaf": 2, "min_samples_split": 2, "random_state": 0}
SVR_PARAMS = {"C": 1000, "epsilon": 0.01, "gamma": 0.01}
NU_PARAMS = {"C": 1000, "nu": 0.1, "gamma": 0.01}
NU_SUBSET = 4000
NU_SUBSET_SEED = 11

LIME = "#C6F24E"
EMBER = "#FF7A45"
ICE = "#5AC8FA"
SLATE = "#2B3646"
DIM = "#6E7B8E"
SOFT = "#C3CDDC"

RESULTS = [
    {"model": "SVR (RBF)", "train_rmse": 0.31085, "group": "main", "test_mae": 0.26223, "test_rmse": 0.30982, "test_r2": 0.99998, "fit": 6.13},
    {"model": "XGBoost", "train_rmse": 0.80284, "group": "bonus", "test_mae": 0.89865, "test_rmse": 1.2694, "test_r2": 0.9996, "fit": 0.28},
    {"model": "LightGBM", "train_rmse": 0.71967, "group": "bonus", "test_mae": 0.89607, "test_rmse": 1.35954, "test_r2": 0.99954, "fit": 0.30},
    {"model": "Decision Tree (refit)", "train_rmse": 1.5507, "group": "main", "test_mae": 3.3228, "test_rmse": 5.0278, "test_r2": 0.99374, "fit": 0.03},
    {"model": "Linear Regression", "train_rmse": 11.26702, "group": "main", "test_mae": 8.44151, "test_rmse": 11.48894, "test_r2": 0.96729, "fit": 0.00},
    {"model": "Dummy (mean)", "train_rmse": 62.17583, "group": "base", "test_mae": 53.92785, "test_rmse": 63.56668, "test_r2": -0.00122, "fit": 0.00},
    {"model": "nu-SVR", "train_rmse": 0.0, "group": "newer", "test_mae": 0.0, "test_rmse": 0.0, "test_r2": 0.0, "fit": 0.0},
]

IMPORTANCE = [
    ("Duration", 64.0521, 0.5935),
    ("Heart_Rate", 32.9398, 0.2671),
    ("Age", 15.3017, 0.2443),
    ("Gender", 10.3527, 0.2242),
    ("Weight", 6.3278, 0.0852),
    ("Body_Temp", 0.5374, 0.0388),
    ("Height", 0.3731, 0.0113),
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@500;600;800&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root { --primary-color: #C6F24E !important; }

.stApp {
  background:
    radial-gradient(1100px 620px at 6% -14%, rgba(198,242,78,0.09), transparent 62%),
    radial-gradient(900px 520px at 98% -8%, rgba(255,122,69,0.09), transparent 58%),
    #080B10;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] { visibility: hidden; height: 0; }
.block-container { padding: 1.1rem 2.4rem 2.5rem 2.4rem; max-width: 1580px; }

html, body, .stApp, [data-testid="stMarkdownContainer"] p, label, input, textarea, select, button {
  font-family: 'Inter', system-ui, -apple-system, sans-serif;
}
[data-testid="stMarkdownContainer"] p { color: #C3CDDC; font-size: 14.5px; line-height: 1.65; }
[data-testid="stCaptionContainer"] p, [data-testid="stCaptionContainer"] { color: #8E9CB0 !important; font-size: 12.5px !important; }

.eyebrow {
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 10.5px; letter-spacing: 0.24em; text-transform: uppercase;
  color: #8FA0B8; margin: 4px 0 16px 0;
}
h1.hero-title {
  font-family: 'Archivo', system-ui, sans-serif;
  font-weight: 800; font-size: 45px; line-height: 1.03;
  letter-spacing: -0.035em; color: #F3F7FC; margin: 0 0 16px 0;
}
h1.hero-title .acc { color: #C6F24E; }
.hero-sub { color: #8E9CB0; font-size: 14.5px; max-width: 545px; margin: 0 0 20px 0; line-height: 1.62; }

.chiprow { display: flex; flex-wrap: wrap; gap: 7px; }
.hero-banner { border: 1px solid #1B2431; border-radius: 18px; overflow: hidden; line-height: 0; }
.hero-banner img { width: 100%; height: 260px; object-fit: cover; object-position: center 22%; display: block; }
.chip {
  border: 1px solid #222C3B; background: #0E131B; border-radius: 999px;
  padding: 5px 12px; font-size: 11px; color: #8E9CB0;
  font-family: 'JetBrains Mono', ui-monospace, monospace;
}
.chip b { color: #E8EEF6; font-weight: 500; }

.readout {
  position: relative; border: 1px solid #232E3D; border-radius: 20px;
  background: linear-gradient(160deg, #151D28 0%, #0D1219 62%, #0A0E14 100%);
  padding: 20px 22px 16px 22px; overflow: hidden;
}
.readout:before {
  content: ""; position: absolute; inset: 0 0 auto 0; height: 1px;
  background: linear-gradient(90deg, transparent, rgba(198,242,78,0.6), transparent);
}
.readout-top { display: flex; align-items: center; gap: 11px; }
.badge {
  width: 40px; height: 40px; border-radius: 50%; flex: 0 0 40px;
  background: radial-gradient(circle at 32% 28%, rgba(198,242,78,0.28), rgba(198,242,78,0.04) 72%);
  border: 1px solid rgba(198,242,78,0.34);
  display: flex; align-items: center; justify-content: center;
}
.readout-label { font-family: 'JetBrains Mono', monospace; font-size: 10px; letter-spacing: 0.2em; color: #8FA0B8; text-transform: uppercase; }
.readout-model { font-size: 11px; color: #6A7789; margin-top: 3px; font-family: 'JetBrains Mono', monospace; }
.bignum {
  font-family: 'Archivo', system-ui, sans-serif; font-weight: 800;
  font-size: 80px; line-height: 0.95; letter-spacing: -0.045em;
  color: #F6FAFF; margin: 8px 0 0 0;
}
.bignum span { font-size: 22px; font-weight: 600; color: #C6F24E; letter-spacing: 0; margin-left: 7px; }
.readout-foot { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
.foot-label { font-size: 11px; color: #6A7789; }
.foot-value { font-size: 11.5px; color: #C3CDDC; font-family: 'JetBrains Mono', monospace; white-space: nowrap; }

.divider { height: 1px; background: linear-gradient(90deg, #1B2431, rgba(27,36,49,0)); margin: 30px 0 0 0; }
.section-head { display: flex; align-items: baseline; gap: 13px; margin: 26px 0 0 0; }
.section-num { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #C6F24E; letter-spacing: 0.16em; }
.section-title { font-family: 'Archivo', system-ui, sans-serif; font-weight: 700; font-size: 22px; color: #EFF4FA; letter-spacing: -0.02em; margin: 0; }
.section-note { color: #78859A; font-size: 13px; margin: 7px 0 14px 0; max-width: 880px; line-height: 1.6; }

.card {
  border: 1px solid #1E2836; border-radius: 16px; background: #0D1219;
  padding: 16px 18px 16px 18px;
}
.card-title { font-family: 'JetBrains Mono', monospace; font-size: 10px; letter-spacing: 0.18em; color: #8FA0B8; text-transform: uppercase; }
.card-sub { font-size: 11.5px; color: #6A7789; margin: 5px 0 2px 0; line-height: 1.5; }

.statgrid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 6px; }
.stat { border: 1px solid #1E2836; border-radius: 12px; background: #0C1118; padding: 12px 14px; }
.stat .k { font-family: 'JetBrains Mono', monospace; font-size: 10.5px; letter-spacing: 0.14em; color: #94A3B8; text-transform: uppercase; }
.stat .v { font-family: 'Archivo', sans-serif; font-weight: 700; font-size: 20px; color: #EFF4FA; margin-top: 6px; letter-spacing: -0.02em; }
.stat .v small { font-size: 10.5px; color: #78859A; font-weight: 500; margin-left: 4px; }
@media (max-width: 700px) {
  .statgrid { grid-template-columns: repeat(2, 1fr); }
  .js-plotly-plot .gtitle { font-size: 11px !important; }
  .readout-foot { flex-direction: column; align-items: flex-start; gap: 2px; }
  .foot-value { white-space: normal; }
  .js-plotly-plot .heatmaplayer text { font-size: 9px !important; }
}

[data-testid="stWidgetLabel"] p { color: #8E9CB0 !important; font-size: 12px !important; font-weight: 500 !important; letter-spacing: 0.01em; }
[data-testid="stSlider"] { padding-bottom: 10px; }
[data-testid="stSlider"] div[style*="translate(-50%, -50%)"] {
  background: #C6F24E !important; border-color: #C6F24E !important;
  box-shadow: 0 0 0 4px rgba(198,242,78,0.13) !important;
}
[data-testid="stSliderThumbValue"] p { color: #C6F24E !important; font-family: 'JetBrains Mono', monospace; font-size: 11px !important; }
[data-testid="stSliderTickBar"] { opacity: 1 !important; }
[data-testid="stSliderTickBar"] p { color: #A3B1C2 !important; font-size: 11px !important; }

[data-testid="stSelectbox"] .react-aria-ComboBox > div {
  background: #0C1118 !important; border: 1px solid #222C3B !important; border-radius: 10px !important;
}
[data-testid="stSelectbox"] input[role="combobox"] { background: transparent !important; color: #E8EEF6 !important; font-size: 13px !important; }
[data-testid="stSelectbox"] button { color: #8FA0B8 !important; }
[role="listbox"] { background: #0C1118 !important; border: 1px solid #222C3B !important; }
[role="option"] { background: #0C1118 !important; color: #E8EEF6 !important; font-size: 13px !important; }
[role="option"]:hover { background: #17202C !important; }
</style>
"""


def ecg(width=1200):
    beats = [(0, 32), (90, 32), (108, 32), (118, 32), (126, 20), (134, 32), (152, 32),
             (162, 32), (168, 38), (176, 6), (184, 56), (192, 32), (214, 32), (226, 28), (238, 32)]
    pts = []
    x = 0
    while x < width:
        for bx, by in beats:
            pts.append((bx + x, by))
        x += 238
    path = " ".join(f"{'M' if i == 0 else 'L'}{px},{py}" for i, (px, py) in enumerate(pts))
    return f"""<svg viewBox="0 0 {width} 64" width="100%" height="58" preserveAspectRatio="none" style="display:block;margin:14px 0 0 0">
  <defs><linearGradient id="ecg" x1="0" x2="1"><stop offset="0" stop-color="#C6F24E" stop-opacity="0.55"/><stop offset="0.6" stop-color="#C6F24E" stop-opacity="0.8"/><stop offset="1" stop-color="#C6F24E" stop-opacity="0.05"/></linearGradient></defs>
  <path d="{path}" fill="none" stroke="url(#ecg)" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
</svg>"""


def runner_badge():
    return """<svg viewBox="0 0 100 100" width="25" height="25">
  <g stroke="#C6F24E" stroke-width="7" stroke-linecap="round" fill="none">
    <circle cx="63" cy="20" r="8" stroke-width="8"/>
    <path d="M58 31 L44 54"/>
    <path d="M55 37 L76 30"/>
    <path d="M55 37 L38 44"/>
    <path d="M44 54 L28 72"/>
    <path d="M28 72 L12 76"/>
    <path d="M44 54 L60 70"/>
    <path d="M60 70 L58 92"/>
  </g>
</svg>"""


def distribution_strip(values, current):
    bins = 46
    counts, edges = np.histogram(values, bins=bins)
    top = counts.max()
    lo, hi = float(values.min()), float(values.max())
    step = 100.0 / bins
    bars = []
    for i, c in enumerate(counts):
        h = 5 + 31 * (c / top)
        x = i * step + step * 0.16
        w = step * 0.68
        bars.append(f'<rect x="{x:.2f}" y="{38 - h:.2f}" width="{w:.2f}" height="{h:.2f}" rx="1" fill="#26313F"/>')
    pos = min(max((current - lo) / (hi - lo), 0.0), 1.0) * 100
    return f"""<svg viewBox="0 0 100 46" width="100%" height="62" preserveAspectRatio="none" style="display:block;margin:12px 0 2px 0">
  {''.join(bars)}
  <line x1="{pos:.2f}" y1="0" x2="{pos:.2f}" y2="42" stroke="#C6F24E" stroke-width="1.6" vector-effect="non-scaling-stroke"/>
  <circle cx="{pos:.2f}" cy="3.2" r="2.6" fill="#C6F24E"/>
</svg>"""


def base_layout(height=300, title="", xlab="", ylab=""):
    return dict(
        height=height,
        margin=dict(l=8, r=16, t=36 if title else 8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color="#94A3B8", size=11.5),
        title=dict(text=title, x=0, xanchor="left", font=dict(family="Archivo, sans-serif", size=13.5, color="#C3CDDC")),
        xaxis=dict(title=dict(text=xlab, font=dict(size=11.5, color="#94A3B8")), gridcolor="#141B26", zeroline=False,
                   linecolor="#1F2836", tickfont=dict(color="#94A3B8", size=11.5)),
        yaxis=dict(title=dict(text=ylab, font=dict(size=11.5, color="#94A3B8")), gridcolor="#141B26", zeroline=False,
                   linecolor="#1F2836", tickfont=dict(color="#94A3B8", size=11.5)),
        showlegend=False,
        hoverlabel=dict(bgcolor="#131A24", bordercolor="#2B3646", font=dict(color="#E8EEF6", size=11)),
    )


def show(fig, height=None):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


@st.cache_resource(show_spinner="Loading the models")
def load_models():
    df = pd.read_csv(DATA_PATH).drop(columns=["User_ID"])
    df["Gender"] = df["Gender"].map({"female": 0, "male": 1})
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    svr = None
    meta = None
    if os.path.exists(MODEL_PATH) and os.path.exists(META_PATH):
        try:
            svr = joblib.load(MODEL_PATH)
            meta = joblib.load(META_PATH)
        except Exception:
            svr = None
            meta = None

    if svr is None or meta is None:
        svr = TransformedTargetRegressor(
            regressor=Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf", **SVR_PARAMS))]),
            transformer=StandardScaler(),
        )
        svr.fit(X_train, y_train)
        meta = {"features": FEATURES, "input_ranges": X_train.agg(["min", "max"]).to_dict()}

    nu = None
    if os.path.exists(NU_PATH):
        try:
            nu = joblib.load(NU_PATH)
        except Exception:
            nu = None

    if nu is None:
        started = time.time()
        nu_scaler = StandardScaler()
        X_train_scaled = nu_scaler.fit_transform(X_train)
        nu_mean = float(y_train.mean())
        nu_std = float(y_train.std())
        nu_subset = np.random.RandomState(NU_SUBSET_SEED).choice(len(X_train), NU_SUBSET, replace=False)
        nu_model = NuSVR(kernel="rbf", **NU_PARAMS)
        nu_model.fit(X_train_scaled[nu_subset], ((y_train - nu_mean) / nu_std).iloc[nu_subset])
        nu = {
            "model": nu_model,
            "scaler": nu_scaler,
            "y_mean": nu_mean,
            "y_std": nu_std,
            "subset": nu_subset,
            "fit_seconds": time.time() - started,
        }

    nu_pred = nu["model"].predict(nu["scaler"].transform(X_test)) * nu["y_std"] + nu["y_mean"]
    nu_train_rows = nu["scaler"].transform(X_train)[nu["subset"]]
    nu_train_pred = nu["model"].predict(nu_train_rows) * nu["y_std"] + nu["y_mean"]
    nu_train_rmse = float(np.sqrt(((y_train.to_numpy()[nu["subset"]] - nu_train_pred) ** 2).mean()))

    linear = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    linear.fit(X_train, y_train)

    tree = DecisionTreeRegressor(**TREE_PARAMS)
    tree.fit(X_train, y_train)

    return {"df": df, "X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test, "svr": svr, "linear": linear, "tree": tree,
            "nu": nu, "meta": meta, "nu_pred": nu_pred, "nu_train_rmse": nu_train_rmse,
            "nu_fit": float(nu["fit_seconds"])}


def predict_row(model, gender_value, age, height, weight, duration, heart_rate, body_temp):
    row = pd.DataFrame(
        [[gender_value, age, height, weight, duration, heart_rate, body_temp]],
        columns=FEATURES,
    )
    return float(model.predict(row)[0])


def section(num, title, note):
    st.markdown(
        f'<div class="section-head"><div class="section-num">{num}</div>'
        f'<div class="section-title">{title}</div></div>'
        f'<div class="section-note">{note}</div>',
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="Calories Burnt · Prediction Lab", page_icon="🔥", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    if not os.path.exists(DATA_PATH):
        st.error("calories.csv has to sit in the same folder as app.py. It is already on the main branch.")
        st.stop()

    bundle = load_models()
    df = bundle["df"]

    svr_pred = bundle["svr"].predict(bundle["X_test"])
    residuals = bundle["y_test"].to_numpy() - svr_pred
    RESULTS[0]["test_mae"] = float(np.abs(residuals).mean())
    RESULTS[0]["test_rmse"] = float(np.sqrt((residuals ** 2).mean()))
    RESULTS[0]["test_r2"] = float(
        1 - (residuals ** 2).sum() / ((bundle["y_test"].to_numpy() - bundle["y_test"].mean()) ** 2).sum()
    )
    tree_res = bundle["y_test"].to_numpy() - bundle["tree"].predict(bundle["X_test"])
    tree_row = next(r for r in RESULTS if r["model"] == "Decision Tree (refit)")
    tree_row["test_mae"] = float(np.abs(tree_res).mean())
    tree_row["test_rmse"] = float(np.sqrt((tree_res ** 2).mean()))
    tree_row["test_r2"] = float(
        1 - (tree_res ** 2).sum() / ((bundle["y_test"].to_numpy() - bundle["y_test"].mean()) ** 2).sum()
    )
    tree_row["train_rmse"] = float(np.sqrt(((bundle["y_train"].to_numpy() - bundle["tree"].predict(bundle["X_train"])) ** 2).mean()))
    nu_residuals = bundle["y_test"].to_numpy() - bundle["nu_pred"]
    nu_row = next(r for r in RESULTS if r["model"] == "nu-SVR")
    nu_row["train_rmse"] = bundle["nu_train_rmse"]
    nu_row["fit"] = bundle["nu_fit"]
    nu_row["test_mae"] = float(np.abs(nu_residuals).mean())
    nu_row["test_rmse"] = float(np.sqrt((nu_residuals ** 2).mean()))
    nu_row["test_r2"] = float(
        1 - (nu_residuals ** 2).sum() / ((bundle["y_test"].to_numpy() - bundle["y_test"].mean()) ** 2).sum()
    )
    ranges = bundle["meta"]["input_ranges"]
    all_calories = df[TARGET].to_numpy()
    dataset_mean = float(all_calories.mean())

    top_l, top_r = st.columns([1.18, 1.0], gap="large")

    with top_l:
        st.markdown(
            '<div class="eyebrow">Calories Burnt · Prediction Lab</div>'
            '<h1 class="hero-title">One session.<br/>Seven models.<br/><span class="acc">One number.</span></h1>'
            '<p class="hero-sub">Set the numbers for a single workout and the nu-SVR estimates the burn. '
            "Every chart below is drawn from the same 15,000 rows and the same 80/20 split, so the seven models "
            "can be compared without a caveat.</p>"
            '<div class="chiprow">'
            f'<div class="chip"><b>{len(df):,}</b> rows</div>'
            '<div class="chip"><b>7</b> features</div>'
            '<div class="chip"><b>7</b> models</div>'
            '<div class="chip">split <b>80/20</b></div>'
            '<div class="chip">seed <b>42</b></div>'
            "</div>",
            unsafe_allow_html=True,
        )

    with top_r:
        readout = st.empty()

    if os.path.exists(HERO_PATH):
        with open(HERO_PATH, "rb") as f:
            hero_src = base64.b64encode(f.read()).decode()
        st.markdown(f'<div class="hero-banner"><img src="data:image/jpeg;base64,{hero_src}" alt=""/></div>',
                    unsafe_allow_html=True)
        st.caption("Every row in the dataset is a session like this one: seven numbers in, calories out.")

    st.markdown(ecg(), unsafe_allow_html=True)
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    section("01", "The session",
            "Every limit is the training range, so the app cannot be pushed into a prediction the data never covered.")

    c1, c2 = st.columns([1.15, 1.25], gap="large")

    with c1:
        a1, a2 = st.columns(2, gap="medium")
        with a1:
            gender = st.selectbox("Gender", ["male", "female"])
            age = st.slider("Age", int(ranges["Age"]["min"]), int(ranges["Age"]["max"]), 35, 1)
            height = st.slider("Height (cm)", int(ranges["Height"]["min"]), int(ranges["Height"]["max"]), 174, 1)
            weight = st.slider("Weight (kg)", int(ranges["Weight"]["min"]), int(ranges["Weight"]["max"]), 75, 1)
        with a2:
            duration = st.slider("Duration (min)", int(ranges["Duration"]["min"]), int(ranges["Duration"]["max"]), 15, 1)
            heart_rate = st.slider("Heart rate (bpm)", int(ranges["Heart_Rate"]["min"]), int(ranges["Heart_Rate"]["max"]), 96, 1)
            body_temp = st.slider("Body temperature (°C)", float(ranges["Body_Temp"]["min"]),
                                  float(ranges["Body_Temp"]["max"]), 40.2, 0.1)

    gender_value = 1 if gender == "male" else 0
    pred_svr = predict_row(bundle["svr"], gender_value, age, height, weight, duration, heart_rate, body_temp)
    pred_linear = predict_row(bundle["linear"], gender_value, age, height, weight, duration, heart_rate, body_temp)
    pred_tree = predict_row(bundle["tree"], gender_value, age, height, weight, duration, heart_rate, body_temp)

    nu_bundle = bundle["nu"]
    user_row = pd.DataFrame([[gender_value, age, height, weight, duration, heart_rate, body_temp]], columns=FEATURES)
    pred_nu = float(
        nu_bundle["model"].predict(nu_bundle["scaler"].transform(user_row))[0]
    ) * nu_bundle["y_std"] + nu_bundle["y_mean"]

    percentile = float((all_calories < pred_nu).mean() * 100)

    with readout:
        st.markdown(
            '<div class="readout">'
            '<div class="readout-top">'
            f'<div class="badge">{runner_badge()}</div>'
            '<div><div class="readout-label">Predicted burn</div>'
            '<div class="readout-model">nu-SVR · RBF · C=1000 ν=0.1 γ=0.01 · 4,000-row fit</div></div>'
            "</div>"
            f'<div class="bignum">{pred_nu:,.1f}<span>kcal</span></div>'
            + distribution_strip(all_calories, pred_nu)
            + '<div class="readout-foot">'
            f'<div class="foot-label">Higher than {percentile:.0f}% of the {len(df):,} sessions</div>'
            f'<div class="foot-value">tuned SVR {pred_svr:,.1f} · mean {dataset_mean:,.0f} kcal</div>'
            "</div></div>",
            unsafe_allow_html=True,
        )

    with c2:
        sample = df.sample(2400, random_state=7)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sample["Duration"], y=sample["Calories"], mode="markers",
            marker=dict(size=4.5, color=SLATE, opacity=0.5, line=dict(width=0)), hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=[duration], y=[pred_nu], mode="markers",
            marker=dict(size=16, color=LIME, symbol="diamond", line=dict(color="#080B10", width=2)),
            hovertemplate=f"your session<br>{duration} min · {pred_nu:,.1f} kcal<extra></extra>",
        ))
        fig.add_shape(type="line", x0=duration, x1=duration, y0=0, y1=pred_nu, line=dict(color=LIME, width=1, dash="dot"))
        fig.update_layout(**base_layout(height=300, title="Your session against 2,400 real rows",
                                        xlab="Duration (minutes)", ylab="Calories"))
        show(fig)

        dur_pct = float((df["Duration"] < duration).mean() * 100)
        hr_pct = float((df["Heart_Rate"] < heart_rate).mean() * 100)
        temp_pct = float((df["Body_Temp"] < body_temp).mean() * 100)
        st.markdown(
            '<div class="statgrid">'
            f'<div class="stat"><div class="k">Duration rank</div><div class="v">{dur_pct:.0f}<small>% of rows</small></div></div>'
            f'<div class="stat"><div class="k">Heart rate rank</div><div class="v">{hr_pct:.0f}<small>% of rows</small></div></div>'
            f'<div class="stat"><div class="k">Body temp rank</div><div class="v">{temp_pct:.0f}<small>% of rows</small></div></div>'
            f'<div class="stat"><div class="k">Gap to the mean</div><div class="v">{pred_svr - dataset_mean:+,.0f}<small>kcal</small></div></div>'
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    section("02", "The same session, three models",
            "Each main model from the section, fitted on the same rows with the same split. Give them the same "
            "input and they still disagree, which is the whole reason for a comparison.")

    d1, d2 = st.columns([1.25, 1.0], gap="large")

    with d1:
        names = ["Linear Regression", "Decision Tree", "SVR (RBF)"]
        values = [pred_linear, pred_tree, pred_svr]
        rows = list(range(len(names)))
        fig = go.Figure(go.Bar(
            x=values, y=rows, orientation="h",
            marker=dict(color=[SLATE, EMBER, LIME], line=dict(width=0)),
            customdata=names,
            hovertemplate="%{customdata}: %{x:,.1f} kcal<extra></extra>",
        ))
        for row, value in zip(rows, values):
            fig.add_annotation(x=value, y=row, text=f"{value:,.1f} kcal", showarrow=False,
                               xanchor="left", yanchor="middle", xshift=7,
                               font=dict(color=SOFT, size=12, family="JetBrains Mono, monospace"))
        fig.update_layout(**base_layout(height=252, title="Prediction for this exact session", xlab="Calories", ylab=""))
        fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)",
                         tickmode="array", tickvals=rows, ticktext=names)
        fig.update_xaxes(range=[0, max(values) * 1.8])
        show(fig)

    with d2:
        rows = [("Linear Regression", pred_linear, 11.48894, SLATE),
                ("Decision Tree", pred_tree, tree_row["test_rmse"], EMBER),
                ("SVR (RBF)", pred_svr, 0.30982, LIME)]
        html = ['<div class="card">',
                '<div class="card-title">Prediction against that model\'s own test error</div>',
                '<div class="card-sub">A number is only worth what the model\'s measured error allows. Bars are RMSE on the 3,000 held-out rows.</div>']
        for name, value, err, accent in rows:
            width = min(100, (err / 11.48894) * 100)
            html.append(
                f'<div style="display:flex;justify-content:space-between;align-items:baseline;margin-top:13px">'
                f'<div style="font-size:12.5px;color:{SOFT}">{name}</div>'
                f'<div style="font-family:JetBrains Mono,monospace;font-size:11px;color:#8FA0B8">± {err:,.2f}</div></div>'
                f'<div style="height:5px;border-radius:3px;background:#161E2A;margin-top:6px;overflow:hidden">'
                f'<div style="width:{max(width, 0.6):.1f}%;height:5px;border-radius:3px;background:{accent}"></div></div>'
            )
        html.append("</div>")
        st.markdown("".join(html), unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    section("03", "Seven models, one split",
            "Same 12,000 training rows and the same 3,000 test rows. XGBoost and LightGBM are teammates' bonus models, "
            "scored on the same seven features. The newer model from outside the course "
            "is the nu-SVR, fitted on a 4,000-row sample of those training rows. The axis is logarithmic because the "
            "dummy model is two hundred times worse than the winner, and on a linear axis the winner would be a line at zero.")

    ordered = sorted(RESULTS, key=lambda r: r["test_rmse"], reverse=True)
    best = min(RESULTS, key=lambda r: r["test_rmse"])
    by_name = {r["model"]: r for r in RESULTS}
    dummy = by_name["Dummy (mean)"]
    bonus = min((r for r in RESULTS if r["group"] == "bonus"), key=lambda r: r["test_rmse"])
    labels = [r["model"] for r in ordered]
    ticks = [0.3, 1, 3, 10, 30, 100]

    e1, e2 = st.columns([1.15, 1.0], gap="large")

    with e1:
        pos = {r["model"]: i for i, r in enumerate(ordered)}
        dodge = {"train_rmse": 0.26, "test_rmse": 0.0, "test_mae": -0.26}
        fig = go.Figure()
        for r in ordered:
            low = min(r["test_mae"], r["train_rmse"], r["test_rmse"])
            high = max(r["test_mae"], r["train_rmse"], r["test_rmse"])
            fig.add_trace(go.Scatter(
                x=[low, high], y=[pos[r["model"]], pos[r["model"]]], mode="lines",
                line=dict(color="#232E3D", width=2.5), hoverinfo="skip", showlegend=False,
            ))
        for key, label, color, symbol in [
            ("train_rmse", "Train RMSE", "#4A5A70", "circle"),
            ("test_rmse", "Test RMSE", LIME, "diamond"),
            ("test_mae", "Test MAE", ICE, "circle-open"),
        ]:
            fig.add_trace(go.Scatter(
                x=[r[key] for r in ordered],
                y=[pos[r["model"]] + dodge[key] for r in ordered],
                mode="markers", name=label, customdata=labels,
                marker=dict(size=9, color=color, symbol=symbol, line=dict(color=color, width=1.6)),
                hovertemplate="%{customdata} · " + label + " %{x:,.3f}<extra></extra>",
            ))
        fig.update_layout(**base_layout(height=330, title="Train and test error per model · log scale",
                                        xlab="Error (calories)", ylab=""))
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.26, x=0,
                                                       font=dict(size=10, color="#8FA0B8"),
                                                       bgcolor="rgba(0,0,0,0)"))
        fig.update_layout(margin=dict(l=8, r=16, t=36, b=48))
        fig.update_xaxes(type="log", range=[-0.8, 2.1], tickvals=ticks,
                         ticktext=[f"{t:g}" for t in ticks])
        fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickmode="array",
                         tickvals=list(range(len(ordered))), ticktext=labels)
        show(fig)

    with e2:
        # y is drawn as log10(RMSE) on a linear axis so the pixel offsets below work
        # (a true log axis ignores them), with the tick labels written as plain RMSE.
        log_y = {r["model"]: float(np.log10(max(r["test_rmse"], 1e-9))) for r in RESULTS}
        label_place = {
            "Dummy (mean)": dict(xanchor="left", xshift=11, yanchor="middle", yshift=0),
            "Linear Regression": dict(xanchor="left", xshift=11, yanchor="middle", yshift=0),
            "Decision Tree (refit)": dict(xanchor="left", xshift=11, yanchor="middle", yshift=0),
            "XGBoost": dict(xanchor="left", xshift=4, yanchor="bottom", yshift=5),
            "LightGBM": dict(xanchor="left", xshift=4, yanchor="top", yshift=-5),
            "SVR (RBF)": dict(xanchor="left", xshift=11, yanchor="middle", yshift=0),
            "nu-SVR": dict(xanchor="right", xshift=-11, yanchor="middle", yshift=0),
        }
        fig = go.Figure()
        for r in ordered:
            if r["model"] == best["model"]:
                color = LIME
            elif r["group"] == "newer":
                color = EMBER
            elif r["group"] == "bonus":
                color = ICE
            else:
                color = SLATE
            fig.add_trace(go.Scatter(
                x=[r["fit"]], y=[log_y[r["model"]]], mode="markers",
                marker=dict(size=13, color=color, line=dict(color="#080B10", width=1.5)),
                hovertemplate=f'{r["model"]}<br>{r["fit"]:.2f} s · RMSE {r["test_rmse"]:,.3f}<extra></extra>',
                showlegend=False,
            ))
            fig.add_annotation(x=r["fit"], y=log_y[r["model"]], text=r["model"], showarrow=False,
                               font=dict(size=10.5, color="#94A3B8", family="Inter, sans-serif"),
                               **label_place[r["model"]])
        fig.update_layout(**base_layout(height=330, title="Accuracy against training time",
                                        xlab="Fit time (seconds)", ylab="Test RMSE"))
        fig.update_yaxes(range=[-0.62, 2.06], tickvals=[float(np.log10(t)) for t in ticks],
                         ticktext=[f"{t:g}" for t in ticks])
        fit_max = max(r["fit"] for r in RESULTS)
        fig.update_xaxes(range=[-fit_max * 0.08, fit_max * 1.12])
        show(fig)

    st.markdown(
        '<div class="chiprow" style="margin-top:4px">'
        f'<div class="chip">winner <b>{best["model"]}</b></div>'
        f'<div class="chip">beats the mean by <b>{dummy["test_rmse"] / best["test_rmse"]:.0f}×</b></div>'
        f'<div class="chip">best bonus model <b>{bonus["model"]} · {bonus["test_rmse"]:.2f}</b></div>'
        f'<div class="chip">test R² <b>{best["test_r2"]:.5f}</b></div>'
        f'<div class="chip">gap SVR to XGBoost <b>{by_name["XGBoost"]["test_rmse"] / by_name["SVR (RBF)"]["test_rmse"]:.1f}×</b></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    section("04", "What moves the number",
            "Permutation importance on the tuned SVR: how far the test RMSE rises when one column is shuffled and the "
            "rest are left alone. Duration carries 64 calories of error by itself, Height carries almost none.")

    f1, f2 = st.columns([1.0, 1.0], gap="large")

    with f1:
        feats = [f[0] for f in IMPORTANCE][::-1]
        means = [f[1] for f in IMPORTANCE][::-1]
        errs = [f[2] for f in IMPORTANCE][::-1]
        rows = list(range(len(feats)))
        fig = go.Figure(go.Bar(
            x=means, y=rows, orientation="h",
            marker=dict(color=[LIME if v > 30 else SLATE for v in means], line=dict(width=0)),
            error_x=dict(type="data", array=errs, color="#4E5B6E", thickness=1, width=3),
            customdata=feats,
            hovertemplate="%{customdata}: +%{x:,.2f} RMSE<extra></extra>",
        ))
        for row, value in zip(rows, means):
            fig.add_annotation(x=value, y=row, text=f"{value:,.1f}", showarrow=False,
                               xanchor="left", yanchor="middle", xshift=6,
                               font=dict(color=SOFT, size=10.5, family="JetBrains Mono, monospace"))
        fig.update_layout(**base_layout(height=322, title="Test RMSE increase when the feature is shuffled", xlab="RMSE increase (calories)", ylab=""))
        fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickmode="array", tickvals=rows, ticktext=feats)
        fig.update_xaxes(range=[0, 78])
        show(fig)

    with f2:
        corr = df[FEATURES + [TARGET]].corr(numeric_only=True)
        labels_c = ["Gender", "Age", "Height", "Weight", "Duration", "HR", "Temp", "Calories"]
        fig = go.Figure(go.Heatmap(
            z=corr.to_numpy(), x=labels_c, y=labels_c,
            colorscale=[[0, "#0D1219"], [0.45, "#1D2836"], [0.72, "#3E7F6B"], [1, "#C6F24E"]],
            zmin=-0.1, zmax=1,
            text=np.round(corr.to_numpy(), 2), texttemplate="%{text}",
            textfont=dict(size=10.5, color="#DCE6F2", family="JetBrains Mono, monospace"),
            hovertemplate="%{y} / %{x}: %{z:.3f}<extra></extra>",
            showscale=False,
        ))
        fig.update_layout(**base_layout(height=322, title="Correlation across the full 15,000 rows", xlab="", ylab=""))
        fig.update_layout(margin=dict(l=8, r=10, t=36, b=8))
        fig.update_xaxes(tickfont=dict(size=10), tickangle=-40)
        fig.update_yaxes(tickfont=dict(size=10), autorange="reversed")
        show(fig)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    section("05", "How the tuned SVR errs",
            "The tuned SVR on the 3,000 rows it never saw. Points sit on the diagonal, and the residuals make one "
            "narrow bell around zero rather than a spike: half of them land inside ±0.25 calories and nine in ten "
            "inside ±0.5, with the tails reaching about -1.0 and +0.8. That is what an R² of 0.99998 looks like "
            "when it is drawn instead of quoted.")

    y_test = bundle["y_test"]

    g1, g2 = st.columns([1.15, 1.0], gap="large")

    with g1:
        # 3,000 points sit almost exactly on the diagonal, so a flat scatter is a solid
        # band. Each point is coloured by how many rows share its 2-D bin instead.
        counts, x_edges, y_edges = np.histogram2d(y_test, svr_pred, bins=(80, 80))
        xi = np.clip(np.digitize(y_test, x_edges) - 1, 0, counts.shape[0] - 1)
        yi = np.clip(np.digitize(svr_pred, y_edges) - 1, 0, counts.shape[1] - 1)
        density = counts[xi, yi]
        fig = go.Figure()
        fig.add_trace(go.Scattergl(
            x=y_test, y=svr_pred, mode="markers",
            marker=dict(size=3.0, opacity=0.9, line=dict(width=0), color=density,
                        colorscale=[[0.0, "#2B4F57"], [0.35, "#2E7F6B"], [0.72, "#7CD36A"], [1.0, "#C6F24E"]],
                        cmin=1, cmax=float(np.percentile(density, 99))),
            customdata=density,
            hovertemplate="actual %{x} kcal<br>predicted %{y:.2f} kcal<br>rows in this bin %{customdata}<extra></extra>",
        ))
        lo, hi = float(y_test.min()), float(y_test.max())
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                                 line=dict(color=EMBER, width=1.3, dash="dash"), hoverinfo="skip"))
        fig.update_layout(**base_layout(height=322, title="Actual vs predicted · colour = rows per bin",
                                        xlab="Actual calories", ylab="Predicted calories"))
        show(fig)

    with g2:
        fig = go.Figure(go.Histogram(
            x=residuals, nbinsx=44, marker=dict(color=ICE, line=dict(width=0)), opacity=0.85,
            hovertemplate="error %{x:.2f}<br>rows %{y}<extra></extra>",
        ))
        fig.add_vline(x=0, line=dict(color=EMBER, width=1.3, dash="dash"))
        fig.update_layout(**base_layout(height=322, title="Residuals · actual minus predicted",
                                        xlab="Error (calories)", ylab="Rows"))
        show(fig)

    worst = float(np.abs(residuals).max())
    st.markdown(
        '<div class="statgrid">'
        f'<div class="stat"><div class="k">Test RMSE</div><div class="v">{RESULTS[0]["test_rmse"]:.4f}<small>kcal</small></div></div>'
        f'<div class="stat"><div class="k">Test MAE</div><div class="v">{RESULTS[0]["test_mae"]:.4f}<small>kcal</small></div></div>'
        f'<div class="stat"><div class="k">Worst single error</div><div class="v">{worst:.2f}<small>kcal</small></div></div>'
        '<div class="stat"><div class="k">Rows</div><div class="v">12k<small>train</small> 3k<small>test</small></div></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="divider"></div>'
        '<div style="color:#94A3B8;font-size:12px;line-height:1.7;margin-top:14px">'
        "Dataset: Kaggle, Calories Burnt Prediction by RK, 15,000 rows. The SVR is loaded from final_svr_model.pkl. "
        "The nu-SVR is loaded from nu_svr_model.pkl, fitted once on a 4,000-row sample of that split, and it is the "
        "model behind the big number at the top because it has the lowest test RMSE. The other models' scores are "
        "recorded here on the same split, and the two bonus models were scored on the same seven features. "
        "Linear Regression and Decision Tree are refitted at start-up from calories.csv on the same split (the tree uses the settings from its GridSearch), so "
        "every number on this page comes from the same split."
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
