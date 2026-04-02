import os
import pickle

import pandas as pd
import streamlit as st

_BASE = os.path.dirname(os.path.abspath(__file__))
_MODEL_PATH = os.path.join(_BASE, "model.pkl")


@st.cache_resource
def load_model_bundle():
    with open(_MODEL_PATH, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict) and "model" in obj:
        return obj["model"], obj.get("feature_columns")
    return obj, None


st.set_page_config(
    page_title="Delivery ETA",
    page_icon="🚴",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700&display=swap');
      html, body, [class*="css"] { font-family: 'Outfit', system-ui, sans-serif; }
      header[data-testid="stHeader"] { background: transparent; }
      .block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1180px; }
      .shell {
        background: radial-gradient(1200px 400px at 10% -10%, rgba(255, 138, 76, 0.18), transparent 55%),
                    radial-gradient(800px 320px at 90% 0%, rgba(124, 92, 255, 0.14), transparent 50%),
                    linear-gradient(180deg, rgba(15, 23, 42, 0.03) 0%, transparent 120px);
        border-radius: 20px;
        padding: 2rem 1.75rem 1.75rem;
        margin-bottom: 1.75rem;
        border: 1px solid rgba(148, 163, 184, 0.35);
        box-shadow: 0 1px 0 rgba(255,255,255,0.06) inset;
      }
      .brand {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.2em;
        text-transform: uppercase;
        color: #f97316;
        margin: 0 0 0.35rem 0;
      }
      .hero-title {
        font-size: clamp(1.65rem, 3vw, 2.1rem);
        font-weight: 700;
        letter-spacing: -0.035em;
        line-height: 1.15;
        margin: 0 0 0.65rem 0;
        background: linear-gradient(120deg, #0f172a 0%, #334155 45%, #0f172a 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
      }
      @media (prefers-color-scheme: dark) {
        .hero-title {
          background: linear-gradient(120deg, #f8fafc 0%, #cbd5e1 50%, #f8fafc 100%);
          -webkit-background-clip: text;
          background-clip: text;
        }
      }
      .hero-sub {
        font-size: 1.02rem;
        line-height: 1.6;
        margin: 0;
        max-width: 36rem;
        opacity: 0.88;
      }
      .chip-row { margin-top: 1.15rem; display: flex; flex-wrap: wrap; gap: 0.45rem; }
      .chip {
        font-size: 0.75rem;
        font-weight: 500;
        padding: 0.32rem 0.72rem;
        border-radius: 999px;
        background: rgba(249, 115, 22, 0.1);
        color: inherit;
        border: 1px solid rgba(249, 115, 22, 0.22);
      }
      .chip.v2 { background: rgba(124, 92, 255, 0.1); border-color: rgba(124, 92, 255, 0.22); }
      .panel-title {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        opacity: 0.55;
        margin: 0 0 0.75rem 0;
      }
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(148, 163, 184, 0.06) !important;
        border: 1px solid rgba(148, 163, 184, 0.28) !important;
        border-radius: 16px !important;
        padding: 1rem 0.85rem 0.85rem !important;
        box-shadow: 0 12px 40px -24px rgba(15, 23, 42, 0.35);
      }
      .stButton > button {
        border-radius: 12px;
        font-weight: 600;
        padding: 0.65rem 1.25rem;
        border: none;
        background: linear-gradient(135deg, #f97316 0%, #ea580c 100%);
        color: white !important;
        box-shadow: 0 8px 24px -8px rgba(234, 88, 12, 0.55);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
      }
      .stButton > button:hover {
        box-shadow: 0 12px 28px -6px rgba(234, 88, 12, 0.6);
      }
      .summary-card {
        border-radius: 16px;
        padding: 1.1rem 1.15rem;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background: rgba(148, 163, 184, 0.06);
        height: 100%;
      }
      .summary-card h4 {
        margin: 0 0 0.85rem 0;
        font-size: 0.95rem;
        font-weight: 600;
      }
      .kv { display: flex; justify-content: space-between; gap: 1rem; font-size: 0.88rem; padding: 0.35rem 0; border-bottom: 1px solid rgba(148,163,184,0.15); }
      .kv:last-child { border-bottom: none; }
      .kv span:last-child { font-weight: 600; opacity: 0.95; }
      .result-shell {
        margin-top: 1.5rem;
        border-radius: 18px;
        padding: 1.5rem 1.5rem 1.35rem;
        text-align: center;
        border: 1px solid rgba(34, 197, 94, 0.35);
        background: linear-gradient(165deg, rgba(34, 197, 94, 0.14) 0%, rgba(34, 197, 94, 0.04) 100%);
        box-shadow: 0 16px 48px -28px rgba(22, 163, 74, 0.45);
      }
      .result-num {
        font-size: clamp(2.1rem, 5vw, 2.75rem);
        font-weight: 700;
        letter-spacing: -0.03em;
        line-height: 1.1;
        color: #16a34a;
      }
      @media (prefers-color-scheme: dark) {
        .result-num { color: #4ade80; }
      }
      .result-label { font-size: 0.92rem; opacity: 0.75; margin-top: 0.35rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

model, feature_columns = load_model_bundle()

st.markdown(
    """
    <div class="shell">
      <p class="brand">SmartETA: Food Delivery Time Prediction System</p>
      <p class="hero-title">How long until the order arrives?</p>
      <p class="hero-sub">
        Adjust restaurant load, weather, and when the order was placed. The model returns an estimated delivery duration.
      </p>
      <div class="chip-row">
        <span class="chip">XGBoost regressor</span>
        <span class="chip v2">Time & weather features</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

col_form, col_side = st.columns([1.25, 0.75], gap="large")

day_options = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

with col_form:
    st.markdown('<p class="panel-title">Parameters</p>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("**Restaurant**")
        r1, r2 = st.columns(2)
        with r1:
            rating = st.slider("Star rating", 1.0, 5.0, 4.0, help="Average restaurant rating")
        with r2:
            prep_time = st.number_input("Kitchen prep (minutes)", min_value=1, value=20)

        st.markdown("**Weather**")
        w1, w2 = st.columns(2)
        with w1:
            temp = st.number_input("Temperature (°C)", value=15.0)
        with w2:
            precip = st.number_input("Precipitation", min_value=0.0, value=0.0)

        st.markdown("**When**")
        t1, t2, t3 = st.columns(3)
        with t1:
            is_weekend = st.selectbox(
                "Weekend",
                [False, True],
                format_func=lambda x: "Yes" if x else "No",
            )
        with t2:
            is_holiday = st.selectbox(
                "Holiday",
                [False, True],
                format_func=lambda x: "Yes" if x else "No",
            )
        with t3:
            day = st.selectbox(
                "Weekday",
                list(range(7)),
                format_func=lambda i: day_options[i],
            )

        hour = st.slider("Order hour (24h clock)", 0, 23, 12)

    predict = st.button("Run prediction", type="primary", use_container_width=True)

with col_side:
    st.markdown('<p class="panel-title">Current scenario</p>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="summary-card">
          <h4>At a glance</h4>
          <div class="kv"><span>Rating</span><span>{rating:.1f} ★</span></div>
          <div class="kv"><span>Prep</span><span>{prep_time} min</span></div>
          <div class="kv"><span>Weather</span><span>{temp:.1f}°C · {precip:.1f} mm</span></div>
          <div class="kv"><span>Slot</span><span>{day_options[day]} · {hour:02d}:00</span></div>
          <div class="kv"><span>Weekend / holiday</span><span>{'Yes' if is_weekend else 'No'} / {'Yes' if is_holiday else 'No'}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if predict:
    row = {
        "restaurant_rating": rating,
        "restaurant_avg_prep_time": int(prep_time),
        "weather_temperature": float(temp),
        "weather_precipitation": float(precip),
        "is_weekend": is_weekend,
        "is_holiday": is_holiday,
        "hour": int(hour),
        "day": int(day),
    }

    X = pd.DataFrame([row])

    if feature_columns is not None:
        X = X.reindex(columns=feature_columns, fill_value=0)
    else:
        X = pd.DataFrame(
            [
                [
                    rating,
                    prep_time,
                    temp,
                    precip,
                    is_weekend,
                    is_holiday,
                    hour,
                    day,
                ]
            ],
            columns=[
                "restaurant_rating",
                "restaurant_avg_prep_time",
                "weather_temperature",
                "weather_precipitation",
                "is_weekend",
                "is_holiday",
                "hour",
                "day",
            ],
        )

    pred = model.predict(X)
    minutes = float(pred[0])

    st.markdown("---")
    st.markdown(
        f"""
        <div class="result-shell">
          <div class="result-num">{minutes:.1f} minutes</div>
          <div class="result-label">Predicted delivery duration</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
