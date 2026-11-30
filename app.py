from datetime import datetime
from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
SCHEMA_PATH = BASE_DIR / "models" / "input_schema.json"
INFO_PATH = BASE_DIR / "models" / "model_info.json"
LOG_PATH = BASE_DIR / "logs" / "predictions_log.csv"

st.set_page_config(page_title="Mental Tiredness Prediction", page_icon="🧠", layout="centered")


@st.cache_resource
def load_artifacts():
    if not (MODEL_PATH.exists() and SCHEMA_PATH.exists()):
        return None, None, {}
    model = joblib.load(MODEL_PATH)
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)
    info = {}
    if INFO_PATH.exists():
        with open(INFO_PATH, "r", encoding="utf-8") as f:
            info = json.load(f)
    return model, schema, info


def pretty(label: str) -> str:
    """'screen_time_min' -> 'Screen Time Min'"""
    return str(label).replace("_", " ").title()


st.title("🧠 Mental Tiredness Prediction App")

model, schema, info = load_artifacts()
if model is None:
    st.error(
        f"Model files not found in `{MODEL_PATH.parent}`. "
        "Run `dvc repro` (or `dvc pull`) to generate `models/model.pkl` "
        "and `models/input_schema.json`."
    )
    st.stop()

# FEATURES come from the schema written by src/model_building.py, so they always
# match the column names/order used in training.
FEATURES = list(schema.keys())

if info:
    st.sidebar.header("Model details")
    st.sidebar.write(f"**Model:** {info.get('display_name', info.get('model_name', 'N/A'))}")
    if "validation_r2_pct" in info:
        st.sidebar.write(f"**Validation R²:** {info['validation_r2_pct']:.1f}%")
    if "validation_rmse" in info:
        st.sidebar.write(f"**Validation RMSE:** {info['validation_rmse']:.3f}")

st.write("Enter the daily habit and work details below:")

inputs = {}
col1, col2 = st.columns(2)
for i, name in enumerate(FEATURES):
    spec = schema[name]
    with (col1 if i % 2 == 0 else col2):
        if spec["type"] == "categorical":
            inputs[name] = st.selectbox(pretty(name), spec["options"])
        elif spec["integer"]:
            inputs[name] = st.number_input(
                pretty(name),
                min_value=int(spec["min"]),
                max_value=int(spec["max"]),
                value=int(spec["default"]),
                step=1,
            )
        else:
            inputs[name] = st.number_input(
                pretty(name),
                min_value=float(spec["min"]),
                max_value=float(spec["max"]),
                value=float(spec["default"]),
                step=0.1,
                format="%.2f",
            )

if st.button("Predict"):
    input_data = pd.DataFrame([inputs], columns=FEATURES)

    prediction = float(model.predict(input_data)[0])
    st.success(f"Predicted Mental Tiredness Score: {prediction:.2f}")

    # Where the prediction sits compared with the training scores
    t_min, t_max = info.get("target_min"), info.get("target_max")
    if t_min is not None and t_max is not None and t_max > t_min:
        position = min(max((prediction - t_min) / (t_max - t_min), 0.0), 1.0)
        st.progress(position)
        st.caption(
            f"Training score range: {t_min:.1f} to {t_max:.1f} "
            f"(average {info.get('target_mean', float('nan')):.1f}). "
            "This is a model estimate, not a medical diagnosis."
        )

    # Log the prediction (monitoring). Never let logging break the app.
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        row = {"timestamp": datetime.now().isoformat(timespec="seconds"),
               **inputs, "prediction": prediction}
        pd.DataFrame([row]).to_csv(
            LOG_PATH, mode="a", header=not LOG_PATH.exists(), index=False
        )
    except OSError:
        pass

if LOG_PATH.exists():
    with st.expander("Recent predictions (monitoring log)"):
        st.dataframe(pd.read_csv(LOG_PATH).tail(10), use_container_width=True)
