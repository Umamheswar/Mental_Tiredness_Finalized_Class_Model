"""Data drift monitoring module for production inference tracking.

Compares production inference logs against the baseline training data.
 - Numeric features     -> Kolmogorov-Smirnov (KS) two-sample test
 - Categorical features -> Chi-square test of homogeneity
Also reports how far the average predicted score has moved away from the
average training score (informational, not part of the dataset-drift vote).

Generates structured JSON metrics, an HTML dashboard and a Markdown alert.
"""
from pathlib import Path
import argparse
import datetime
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

TARGET = "mental_tiredness_score"
PREDICTION_COLUMN = "predicted_score"

REFERENCE_DATA_PATH = Path("data/processed/train.csv")
RAW_DATA_PATH = Path("data/raw/mental_tiredness_cleaned.csv")
INFERENCE_LOG_PATH = Path("data/monitoring/inference_logs.csv")
MODEL_PATH = Path("models/model.pkl")
SCHEMA_PATH = Path("models/input_schema.json")

REPORTS_DIR = Path("reports")
DRIFT_JSON_PATH = REPORTS_DIR / "drift_report.json"
DRIFT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DRIFT_ALERT_MD_PATH = REPORTS_DIR / "drift_alert.md"

# Helper columns from Sprint 1 that are never model inputs (same list as
# src/data_ingestion.py).
NON_FEATURE_COLUMNS = [
    "tiredness_category",
    "mood_encoded",
    "work_type_encoded",
    "work_environment_encoded",
    "screen_time_log",
    "screen_time_sqrt",
]


# -----------------------------------------------------------------------------
# Loading helpers
# -----------------------------------------------------------------------------
def load_reference_data(path: Path = REFERENCE_DATA_PATH):
    """Load the baseline (training) data. Falls back to the raw CSV, which is
    the only data file shipped inside the Docker image. Returns None if neither
    exists."""
    path = Path(path)
    if path.exists():
        df = pd.read_csv(path)
    elif RAW_DATA_PATH.exists():
        df = pd.read_csv(RAW_DATA_PATH)
    else:
        return None
    df = df.drop(columns=[c for c in NON_FEATURE_COLUMNS if c in df.columns])
    return df.drop_duplicates().reset_index(drop=True)


def resolve_feature_columns(reference_df=None, schema_path: Path = SCHEMA_PATH):
    """Return (numeric_columns, categorical_columns).

    Uses models/input_schema.json (written by src/model_building.py) when it
    exists, otherwise infers the columns from the reference data."""
    schema_path = Path(schema_path)
    if schema_path.exists():
        with open(schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)
        numeric = [c for c, s in schema.items() if s.get("type") == "numeric"]
        categorical = [c for c, s in schema.items() if s.get("type") == "categorical"]
        return numeric, categorical

    if reference_df is not None:
        cols = [c for c in reference_df.columns
                if c != TARGET and c not in NON_FEATURE_COLUMNS]
        categorical = [c for c in cols if not pd.api.types.is_numeric_dtype(reference_df[c])]
        numeric = [c for c in cols if c not in categorical]
        return numeric, categorical

    raise FileNotFoundError(
        f"Cannot determine feature columns: {schema_path} not found and no reference data given."
    )


def _columns_or_default(reference_df, numeric_columns, categorical_columns):
    if numeric_columns is None and categorical_columns is None:
        return resolve_feature_columns(reference_df)
    return list(numeric_columns or []), list(categorical_columns or [])


def load_inference_logs(log_path: Path = INFERENCE_LOG_PATH) -> pd.DataFrame:
    """Robustly load production inference logs with error recovery."""
    log_path = Path(log_path)
    empty = pd.DataFrame(columns=["timestamp", PREDICTION_COLUMN])
    if not log_path.exists() or log_path.stat().st_size == 0:
        return empty

    try:
        df = pd.read_csv(log_path)
    except Exception:
        # Skip malformed lines from legacy writes
        try:
            df = pd.read_csv(log_path, on_bad_lines="skip")
        except Exception:
            return empty

    for col in ("timestamp", PREDICTION_COLUMN):
        if col not in df.columns:
            df[col] = np.nan
    return df


def log_inference(
    input_df: pd.DataFrame,
    prediction: float,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """Append one inference (inputs + predicted score) to the monitoring log.

    If the log already exists, the new row is aligned to its header so the CSV
    stays consistent even if the feature list changes later."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    row = {"timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    for col in input_df.columns:
        row[col] = input_df[col].iloc[0]
    row[PREDICTION_COLUMN] = float(prediction)

    exists = log_path.exists() and log_path.stat().st_size > 0
    if exists:
        header = pd.read_csv(log_path, nrows=0).columns.tolist()
    else:
        header = list(row.keys())

    pd.DataFrame([row]).reindex(columns=header).to_csv(
        log_path, mode="a", index=False, header=not exists
    )


def generate_sample_inferences(
    reference_df: pd.DataFrame,
    n_samples: int = 50,
    drift: bool = False,
    log_path: Path = INFERENCE_LOG_PATH,
    model_path: Path = MODEL_PATH,
    numeric_columns=None,
    categorical_columns=None,
    seed: int = 42,
    save: bool = True,
) -> pd.DataFrame:
    """Create synthetic production traffic by resampling the reference data.

    drift=False -> bootstrap sample (looks like training data).
    drift=True  -> numeric features shifted +1.5 std (kept inside the training
                   range) and categorical features dominated by the rarest
                   category. Used for demos and tests.
    Predicted scores come from the champion model when available, else NaN."""
    rng = np.random.RandomState(seed)
    numeric, categorical = _columns_or_default(reference_df, numeric_columns, categorical_columns)
    feature_cols = [c for c in reference_df.columns if c in set(numeric + categorical)]

    sample = (
        reference_df[feature_cols]
        .sample(n=n_samples, replace=True, random_state=seed)
        .reset_index(drop=True)
    )

    if drift:
        for col in numeric:
            ref = pd.to_numeric(reference_df[col], errors="coerce")
            std = float(ref.std(ddof=0)) or 1.0
            shifted = (sample[col] + 1.5 * std).clip(float(ref.min()), float(ref.max()))
            if pd.api.types.is_integer_dtype(reference_df[col]):
                shifted = shifted.round().astype(reference_df[col].dtype)
            sample[col] = shifted
        for col in categorical:
            rarest = reference_df[col].astype(str).value_counts().index[-1]
            mask = rng.rand(n_samples) < 0.8
            sample.loc[mask, col] = rarest

    try:
        import joblib
        scores = joblib.load(model_path).predict(sample)
    except Exception:
        scores = np.full(n_samples, np.nan)

    now = datetime.datetime.now(datetime.timezone.utc)
    sample.insert(0, "timestamp",
                  [(now - datetime.timedelta(minutes=i * 5)).isoformat() for i in range(n_samples)])
    sample[PREDICTION_COLUMN] = np.round(scores, 4)

    if save:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        sample.to_csv(log_path, mode="w", index=False, header=True)
        print(f"Generated {n_samples} sample inference logs (drift={drift}) at: {log_path}")
    return sample


# -----------------------------------------------------------------------------
# Drift analysis
# -----------------------------------------------------------------------------
def _chi_square_test(ref_vals, cur_vals):
    ref_counts = pd.Series(ref_vals).astype(str).value_counts()
    cur_counts = pd.Series(cur_vals).astype(str).value_counts()
    cats = sorted(set(ref_counts.index) | set(cur_counts.index))
    table = np.array([
        [int(ref_counts.get(c, 0)) for c in cats],
        [int(cur_counts.get(c, 0)) for c in cats],
    ])
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2:          # only one category present -> nothing to compare
        return 0.0, 1.0
    chi2, p_val, _, _ = chi2_contingency(table)
    return float(chi2), float(p_val)


def _top_category(vals):
    counts = pd.Series(vals).astype(str).value_counts(normalize=True)
    return f"{counts.index[0]} ({counts.iloc[0]:.0%})"


def analyze_prediction_shift(reference_df, current_df, sigma_threshold: float = 0.5):
    """Compare the average predicted score with the average training score.
    Informational only (predictions are usually less spread out than real
    scores, so a statistical test against the target would be misleading)."""
    if TARGET not in reference_df.columns or PREDICTION_COLUMN not in current_df.columns:
        return None
    ref = pd.to_numeric(reference_df[TARGET], errors="coerce").dropna().values
    cur = pd.to_numeric(current_df[PREDICTION_COLUMN], errors="coerce").dropna().values
    if len(ref) == 0 or len(cur) == 0:
        return None

    ref_std = float(np.std(ref)) or 1.0
    shift = float(np.mean(cur) - np.mean(ref))
    return {
        "reference_target_mean": float(np.mean(ref)),
        "reference_target_std": float(np.std(ref)),
        "current_prediction_mean": float(np.mean(cur)),
        "mean_shift": shift,
        "shift_in_std": shift / ref_std,
        "threshold_std": sigma_threshold,
        "shift_detected": bool(abs(shift / ref_std) > sigma_threshold),
    }


def analyze_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_columns=None,
    categorical_columns=None,
    p_value_threshold: float = 0.05,
    dataset_drift_threshold: float = 0.5,
) -> dict:
    """Run a statistical test per feature to detect data drift."""
    numeric, categorical = _columns_or_default(reference_df, numeric_columns, categorical_columns)
    features_report = {}
    drifted_count = 0

    for col in numeric:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().values
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().values
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
        is_drift = bool(p_val < p_value_threshold)
        drifted_count += int(is_drift)
        features_report[col] = {
            "type": "numeric",
            "test": "Kolmogorov-Smirnov",
            "drift_detected": is_drift,
            "p_value": float(p_val),
            "statistic": float(ks_stat),
            "threshold": p_value_threshold,
            "reference_mean": float(np.mean(ref_vals)),
            "reference_std": float(np.std(ref_vals)),
            "current_mean": float(np.mean(cur_vals)),
            "current_std": float(np.std(cur_vals)),
            "mean_shift": float(np.mean(cur_vals) - np.mean(ref_vals)),
        }

    for col in categorical:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_vals = reference_df[col].dropna().astype(str).values
        cur_vals = current_df[col].dropna().astype(str).values
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        chi2, p_val = _chi_square_test(ref_vals, cur_vals)
        is_drift = bool(p_val < p_value_threshold)
        drifted_count += int(is_drift)
        features_report[col] = {
            "type": "categorical",
            "test": "Chi-square",
            "drift_detected": is_drift,
            "p_value": float(p_val),
            "statistic": float(chi2),
            "threshold": p_value_threshold,
            "reference_top": _top_category(ref_vals),
            "current_top": _top_category(cur_vals),
        }

    total_features = len(features_report)
    drift_share = (drifted_count / total_features) if total_features > 0 else 0.0

    return {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reference_samples": len(reference_df),
        "current_samples": len(current_df),
        "total_features": total_features,
        "drifted_features": drifted_count,
        "drift_share_pct": round(drift_share * 100, 2),
        "dataset_drift_detected": bool(drift_share >= dataset_drift_threshold),
        "dataset_drift_threshold_pct": round(dataset_drift_threshold * 100, 2),
        "features": features_report,
        "prediction_shift": analyze_prediction_shift(reference_df, current_df),
    }


def describe_feature(data: dict):
    """Return (reference_text, production_text, shift_text) for one feature entry."""
    if data.get("type") == "categorical":
        return data["reference_top"], data["current_top"], "-"
    return (
        f"{data['reference_mean']:.2f} (±{data['reference_std']:.2f})",
        f"{data['current_mean']:.2f} (±{data['current_std']:.2f})",
        f"{data['mean_shift']:+.2f}",
    )


# -----------------------------------------------------------------------------
# Reports
# -----------------------------------------------------------------------------
def render_html_report(report: dict, output_path: Path = DRIFT_HTML_PATH):
    """Render a standalone HTML dashboard for the drift analysis."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_color = "#ef4444" if report["dataset_drift_detected"] else "#10b981"
    status_text = "DRIFT DETECTED" if report["dataset_drift_detected"] else "DISTRIBUTION HEALTHY"

    cards = []
    for feat, data in report["features"].items():
        feat_color = "#ef4444" if data["drift_detected"] else "#10b981"
        feat_status = "DRIFT" if data["drift_detected"] else "PASS"
        ref_txt, cur_txt, _ = describe_feature(data)
        cards.append(
            '<div class="card">'
            f'<div class="row"><strong>{feat}</strong>'
            f'<span class="pill" style="background:{feat_color}">{feat_status}</span></div>'
            '<div class="grid">'
            f'<div>Test: <b>{data["test"]}</b></div>'
            f'<div>p-value: <b>{data["p_value"]:.4f}</b></div>'
            f'<div>Statistic: <b>{data["statistic"]:.4f}</b></div>'
            f'<div>Reference: <b>{ref_txt}</b></div>'
            f'<div>Production: <b>{cur_txt}</b></div>'
            '</div></div>'
        )

    pred = report.get("prediction_shift")
    pred_html = ""
    if pred:
        flag = "SHIFTED" if pred["shift_detected"] else "STABLE"
        pred_html = (
            '<h2>Predicted score vs training score (informational)</h2>'
            '<div class="card"><div class="grid">'
            f'<div>Training mean: <b>{pred["reference_target_mean"]:.2f}</b></div>'
            f'<div>Predicted mean: <b>{pred["current_prediction_mean"]:.2f}</b></div>'
            f'<div>Shift: <b>{pred["mean_shift"]:+.2f} ({pred["shift_in_std"]:+.2f} std)</b></div>'
            f'<div>Status: <b>{flag}</b></div></div></div>'
        )

    css = (
        "body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;background:#f8fafc;margin:0;padding:24px;color:#1e293b}"
        ".container{max-width:900px;margin:0 auto}"
        ".header{background:white;padding:24px;border-radius:12px;border:1px solid #e2e8f0;margin-bottom:24px}"
        ".badge{display:inline-block;padding:6px 14px;border-radius:16px;color:white;font-weight:bold;font-size:14px}"
        ".stats{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-top:16px}"
        ".stat{background:#f1f5f9;padding:12px;border-radius:8px;text-align:center}"
        ".num{font-size:20px;font-weight:bold}.label{font-size:12px;color:#64748b}"
        ".card{border:1px solid #e2e8f0;border-radius:8px;padding:16px;margin-bottom:12px;background:white}"
        ".row{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px}"
        ".pill{color:white;padding:3px 10px;border-radius:12px;font-weight:bold;font-size:12px}"
        ".grid{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;font-size:13px;color:#64748b}"
        ".grid b{color:#0f172a}"
    )
    html = (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        '<title>MLOps Data Drift Monitoring</title>'
        f'<style>{css}</style></head><body><div class="container">'
        '<div class="header"><div class="row"><div>'
        '<h1 style="margin:0 0 6px 0;font-size:24px">🧠 Production Data Drift Report</h1>'
        f'<div style="color:#64748b;font-size:13px">Analyzed at: {report["timestamp"]}</div></div>'
        f'<div class="badge" style="background:{status_color}">{status_text}</div></div>'
        '<div class="stats">'
        f'<div class="stat"><div class="num">{report["reference_samples"]}</div><div class="label">Reference Samples</div></div>'
        f'<div class="stat"><div class="num">{report["current_samples"]}</div><div class="label">Production Logs</div></div>'
        f'<div class="stat"><div class="num">{report["drifted_features"]} / {report["total_features"]}</div><div class="label">Drifted Features</div></div>'
        f'<div class="stat"><div class="num">{report["drift_share_pct"]}%</div><div class="label">Drift Share</div></div>'
        '</div></div>'
        '<h2 style="font-size:18px">Feature Drift Tests</h2>'
        + "".join(cards) + pred_html +
        '</div></body></html>'
    )
    output_path.write_text(html, encoding="utf-8")


def generate_alert_markdown(report: dict, output_path: Path = DRIFT_ALERT_MD_PATH) -> str:
    """Generate a Markdown incident report for GitHub Issues, Slack or Step Summary."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    drift_header = (
        "🚨 **HIGH PRIORITY: PRODUCTION DATA DRIFT DETECTED**"
        if report["dataset_drift_detected"]
        else "✅ **PRODUCTION DATA DISTRIBUTION HEALTHY**"
    )

    rows = []
    for feat, data in report["features"].items():
        status = "⚠️ **DRIFT**" if data["drift_detected"] else "✅ OK"
        ref_txt, cur_txt, shift_txt = describe_feature(data)
        rows.append(
            f"| `{feat}` | {data['test']} | {status} | `{data['p_value']:.4f}` | "
            f"`{data['statistic']:.4f}` | `{ref_txt}` | `{cur_txt}` | `{shift_txt}` |"
        )
    table_content = "\n".join(rows)

    pred = report.get("prediction_shift")
    pred_text = ""
    if pred:
        flag = "⚠️ shifted" if pred["shift_detected"] else "✅ stable"
        pred_text = (
            "\n### 🎯 Predicted Score vs Training Score (informational)\n"
            f"- Training mean score: `{pred['reference_target_mean']:.2f}`\n"
            f"- Mean predicted score in production: `{pred['current_prediction_mean']:.2f}`\n"
            f"- Shift: `{pred['mean_shift']:+.2f}` ({pred['shift_in_std']:+.2f} std) - {flag}\n"
        )

    action_text = (
        "⚠️ **Continuous Training Required:** Production feature distributions have deviated significantly "
        "from the baseline training distribution. Triggering automatic pipeline reproduction (`dvc repro`) "
        "and quality gate evaluation."
        if report["dataset_drift_detected"]
        else "✅ **No Action Needed:** Production traffic matches the reference baseline distribution "
             "within statistical tolerance."
    )

    md = f"""# {drift_header}

### 📊 Monitoring Summary
- **Evaluation Timestamp:** `{report['timestamp']}`
- **Drifted Features:** **{report['drifted_features']} of {report['total_features']}** ({report['drift_share_pct']}%)
- **Dataset Drift Threshold:** `{report['dataset_drift_threshold_pct']}%`
- **Reference Training Samples:** `{report['reference_samples']}`
- **Production Inference Samples:** `{report['current_samples']}`

### 🔬 Statistical Drift Tests (Kolmogorov-Smirnov for numeric, Chi-square for categorical)
| Feature | Test | Status | p-value | Statistic | Reference | Production | Mean Shift |
|---|---|---|---|---|---|---|---|
{table_content}
{pred_text}
---
### ⚙️ Action & Continuous Training Status
{action_text}
"""
    output_path.write_text(md, encoding="utf-8")
    return md


def send_drift_alert(report: dict, webhook_url: str = None) -> bool:
    """Send a webhook alert to Slack, Discord or Teams if configured and drift detected."""
    if not report.get("dataset_drift_detected"):
        return False

    target_url = webhook_url or os.getenv("ALERT_WEBHOOK_URL") or os.getenv("SLACK_WEBHOOK_URL")
    if not target_url:
        print("Note: No ALERT_WEBHOOK_URL configured. Markdown alert generated at reports/drift_alert.md.")
        return False

    payload = {
        "text": (
            "🚨 *[MLOps Alert] Production Data Drift Detected!*\n"
            f"• Drifted Features: {report['drifted_features']}/{report['total_features']} ({report['drift_share_pct']}%)\n"
            "• Action: Triggering automated continuous retraining pipeline (`dvc repro`)."
        )
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(target_url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"Alert successfully delivered to webhook (HTTP {resp.status}).")
            return True
    except Exception as e:
        print(f"Warning: Failed to deliver alert to webhook: {e}")
        return False


# -----------------------------------------------------------------------------
# Command line entry point
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Check production data drift against baseline training data.")
    parser.add_argument("--reference", type=Path, default=REFERENCE_DATA_PATH, help="Path to reference training CSV.")
    parser.add_argument("--logs", type=Path, default=INFERENCE_LOG_PATH, help="Path to production inference logs CSV.")
    parser.add_argument("--generate-sample-data", action="store_true", help="Generate synthetic inference logs (overwrites the log file).")
    parser.add_argument("--simulate-drift", action="store_true", help="Generate DRIFTED synthetic traffic for demonstration (overwrites the log file).")
    parser.add_argument("--fail-on-drift", action="store_true", help="Exit with code 1 if dataset drift is detected.")
    parser.add_argument("--webhook-url", type=str, default=None, help="Optional Slack/Discord webhook URL for alerts.")
    args = parser.parse_args()

    ref_df = load_reference_data(args.reference)
    if ref_df is None:
        print(f"Error: Reference training data not found at {args.reference} "
              f"or {RAW_DATA_PATH}. Run dvc repro first.")
        sys.exit(1)

    logs_df = load_inference_logs(args.logs)
    if args.generate_sample_data or args.simulate_drift:
        logs_df = generate_sample_inferences(
            ref_df, n_samples=50, drift=args.simulate_drift, log_path=args.logs
        )
    elif len(logs_df) < 5:
        # Demo fallback only: sample traffic is used in memory, real logs are not overwritten.
        print(f"Inference log {args.logs} has < 5 entries. Using in-memory sample traffic for this check...")
        logs_df = generate_sample_inferences(ref_df, n_samples=50, drift=False, save=False)

    report = analyze_drift(ref_df, logs_df)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(DRIFT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    render_html_report(report, DRIFT_HTML_PATH)
    generate_alert_markdown(report, DRIFT_ALERT_MD_PATH)

    if report["dataset_drift_detected"]:
        send_drift_alert(report, webhook_url=args.webhook_url)

    print("\n=== Data Drift Monitoring Report ===")
    print(f"Status: {'DRIFT DETECTED ⚠️' if report['dataset_drift_detected'] else 'DISTRIBUTION HEALTHY ✅'}")
    print(f"Drifted features: {report['drifted_features']} / {report['total_features']} ({report['drift_share_pct']}%)")
    for feat, data in report["features"].items():
        flag = "DRIFT" if data["drift_detected"] else "OK"
        print(f"  - {feat:28s}: [{flag}] {data['test']:18s} p-val={data['p_value']:.4f}, stat={data['statistic']:.4f}")
    pred = report.get("prediction_shift")
    if pred:
        print(f"Predicted score mean {pred['current_prediction_mean']:.2f} vs training mean "
              f"{pred['reference_target_mean']:.2f} ({pred['shift_in_std']:+.2f} std)")
    print(f"\nSaved JSON report: {DRIFT_JSON_PATH}")
    print(f"Saved HTML report: {DRIFT_HTML_PATH}")
    print(f"Saved Alert Markdown: {DRIFT_ALERT_MD_PATH}")

    if args.fail_on_drift and report["dataset_drift_detected"]:
        print("\nQuality Gate Error: Production data drift exceeds threshold!")
        sys.exit(1)


if __name__ == "__main__":
    main()
