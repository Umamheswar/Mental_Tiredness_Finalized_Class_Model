from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

from src.monitor_drift import (
    INFERENCE_LOG_PATH,
    TARGET,
    analyze_drift,
    describe_feature,
    load_inference_logs,
    load_reference_data,
    log_inference,
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
SCHEMA_PATH = BASE_DIR / "models" / "input_schema.json"
INFO_PATH = BASE_DIR / "models" / "model_info.json"
SELECTION_PATH = BASE_DIR / "reports" / "model_selection.json"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"
COMPARISON_PATH = BASE_DIR / "reports" / "model_comparison.csv"

st.set_page_config(
    page_title="Mental Tiredness MLOps Portal",
    page_icon="🧠",
    layout="wide",
)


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


@st.cache_data
def load_reports():
    selection, metrics = None, None
    if SELECTION_PATH.exists():
        with open(SELECTION_PATH, "r", encoding="utf-8") as f:
            selection = json.load(f)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return selection, metrics


@st.cache_data
def load_reference():
    return load_reference_data()


def pretty(label: str) -> str:
    """'screen_time_min' -> 'Screen Time Min'"""
    return str(label).replace("_", " ").title()


model, schema, info = load_artifacts()
selection, metrics = load_reports()

# -----------------------------------------------------------------------------
# Sidebar: MLOps Model Lineage & System Info
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("🧠 MLOps Platform")
    st.caption("Automated Champion Model Serving")

    if selection and "champion" in selection:
        champ = selection["champion"]
        crit = champ.get("criteria", {})
        st.subheader("🏆 Active Champion")
        st.info(f"**Model:** {champ.get('display_name', champ.get('model_name'))}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Val R²", f"{crit.get('validation_r2_pct', 0.0):.1f}%")
            st.metric("Latency", f"{crit.get('prediction_time_ms', 0.0):.2f} ms")
        with col_b:
            if metrics:
                st.metric("Test R²", f"{metrics.get('r2', 0.0) * 100:.1f}%")
            st.metric("Size", f"{crit.get('model_size_mb', 0.0):.3f} MB")
        if metrics:
            st.metric("Test RMSE", f"{metrics.get('rmse', 0.0):.3f}")

        with st.expander("Selection Rationale"):
            st.write(champ.get("explanation", "Selected via multi-criteria rules."))
    else:
        st.warning("Model metadata not found. Run `dvc repro` to build.")

    st.divider()
    st.subheader("📡 Live Monitoring")
    st.metric("Logged Inferences", len(load_inference_logs(INFERENCE_LOG_PATH)))

    st.caption("Powered by DVC, MLflow, Optuna & Streamlit")

if model is None:
    st.error(
        f"Champion model not found at `{MODEL_PATH}`. "
        "Please run `dvc repro` to train and select the champion model."
    )
    st.stop()

FEATURES = list(schema.keys())

# -----------------------------------------------------------------------------
# Main Application Tabs
# -----------------------------------------------------------------------------
tab_predict, tab_metrics, tab_monitoring = st.tabs([
    "🧠 Live Inference",
    "📊 Model Lineage & Metrics",
    "🛡️ Data Drift & Monitoring",
])

# ------------------ TAB 1: PREDICTION ------------------
with tab_predict:
    st.header("Mental Tiredness Score Prediction")
    st.write("Provide the daily habit and work details below to receive a real-time prediction "
             "from the production champion model:")

    inputs = {}
    col1, col2 = st.columns(2)
    for i, name in enumerate(FEATURES):
        spec = schema[name]
        label = pretty(name)
        with (col1 if i % 2 == 0 else col2):
            if spec["type"] == "categorical":
                inputs[name] = st.selectbox(label, spec["options"])
            elif spec["min"] >= spec["max"]:
                inputs[name] = int(spec["default"]) if spec["integer"] else float(spec["default"])
                st.caption(f"{label}: fixed at {inputs[name]} in the training data")
            elif spec["integer"]:
                inputs[name] = st.slider(
                    label, min_value=int(spec["min"]), max_value=int(spec["max"]),
                    value=int(spec["default"]), step=1,
                )
            else:
                span = float(spec["max"]) - float(spec["min"])
                inputs[name] = st.slider(
                    label, min_value=float(spec["min"]), max_value=float(spec["max"]),
                    value=float(spec["default"]), step=float(max(round(span / 100, 3), 0.001)),
                )

    input_data = pd.DataFrame([inputs], columns=FEATURES)

    if st.button("Predict Score", type="primary"):
        prediction = float(model.predict(input_data)[0])

        # Log inference to the monitoring store (never let logging break the app)
        try:
            log_inference(input_data, prediction)
        except OSError:
            st.warning("Could not write to the monitoring log.")

        st.success(f"### Predicted Mental Tiredness Score: **{prediction:.2f}**")

        t_min, t_max = info.get("target_min"), info.get("target_max")
        if t_min is not None and t_max is not None and t_max > t_min:
            st.progress(min(max((prediction - t_min) / (t_max - t_min), 0.0), 1.0))
            st.caption(
                f"Training score range: {t_min:.1f} to {t_max:.1f} "
                f"(average {info.get('target_mean', float('nan')):.1f})."
            )

        ref_df = load_reference()
        if ref_df is not None and TARGET in ref_df.columns:
            percentile = float((ref_df[TARGET] <= prediction).mean() * 100)
            st.write(f"This score is higher than **{percentile:.0f}%** of the records in the training data.")
        st.caption("Scores are relative to the training data. This is a model estimate, not a medical diagnosis.")

# ------------------ TAB 2: MODEL LINEAGE & METRICS ------------------
with tab_metrics:
    st.header("Model Lineage & Multi-Criteria Benchmark")

    if metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test R²", f"{metrics.get('r2', 0.0):.4f}")
        m2.metric("Test MAE", f"{metrics.get('mae', 0.0):.3f}")
        m3.metric("Test RMSE", f"{metrics.get('rmse', 0.0):.3f}")
        m4.metric("Train/Val R² gap", f"{metrics.get('champion_r2_gap_pct', 0.0):.2f} pp")

    st.write("All 6 candidate models were evaluated across several criteria "
             "(validation R², overfitting gap, size, training time, prediction latency) "
             "to pick the production champion:")

    if COMPARISON_PATH.exists():
        st.dataframe(pd.read_csv(COMPARISON_PATH), use_container_width=True)
    elif selection:
        st.json(selection)
    else:
        st.info("Run `dvc repro` to generate comparison metrics.")

# ------------------ TAB 3: DATA DRIFT MONITORING ------------------
with tab_monitoring:
    st.header("Production Data Drift & Quality Monitoring")
    st.write(
        "Monitoring production inputs against the reference training dataset using the "
        "**Kolmogorov-Smirnov (KS) test** for numeric features and the "
        "**Chi-square test** for categorical features."
    )

    run_check = st.button("Run Drift Check", type="primary")

    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    if not log_df.empty:
        st.write(f"**Total production records logged:** `{len(log_df)}`")

        if run_check or len(log_df) >= 5:
            ref_df = load_reference()
            if ref_df is not None:
                report = analyze_drift(ref_df, log_df)

                status_color = "red" if report["dataset_drift_detected"] else "green"
                status_msg = "⚠️ DRIFT DETECTED" if report["dataset_drift_detected"] else "✅ HEALTHY DISTRIBUTION"

                st.markdown(f"#### Status: :{status_color}[{status_msg}]")
                st.write(
                    f"Drifted features: **{report['drifted_features']} / {report['total_features']}** "
                    f"({report['drift_share_pct']}%)"
                )

                drift_rows = []
                for feat, d in report["features"].items():
                    ref_txt, cur_txt, shift_txt = describe_feature(d)
                    drift_rows.append({
                        "Feature": feat,
                        "Test": d["test"],
                        "Status": "DRIFT ⚠️" if d["drift_detected"] else "HEALTHY ✅",
                        "p-value": round(d["p_value"], 4),
                        "Statistic": round(d["statistic"], 4),
                        "Reference": ref_txt,
                        "Production": cur_txt,
                        "Shift": shift_txt,
                    })
                st.dataframe(pd.DataFrame(drift_rows), use_container_width=True)

                pred = report.get("prediction_shift")
                if pred:
                    st.write(
                        f"**Predicted score:** production mean `{pred['current_prediction_mean']:.2f}` vs "
                        f"training mean `{pred['reference_target_mean']:.2f}` "
                        f"({pred['shift_in_std']:+.2f} std) - "
                        f"{'⚠️ shifted' if pred['shift_detected'] else '✅ stable'}"
                    )
            else:
                st.warning("Reference training data not found, so drift cannot be computed.")

        with st.expander("View Recent Production Logs (Last 10 Requests)"):
            st.dataframe(log_df.tail(10), use_container_width=True)
    else:
        st.info("No production inferences logged yet. Head over to the 'Live Inference' tab to submit predictions.")
