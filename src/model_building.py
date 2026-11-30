"""Model building with automated multi-criteria champion selection (REGRESSION).

Step 1  Train all six models (Optuna search + K-fold CV per model).
Step 2  Measure the criteria per model:
        model size (MB), training time (s), prediction time (ms),
        training R2 (%), validation R2 (%), R2 gap (pp), validation RMSE.
Step 3  Apply selection rules:
        - R2 gap (train - validation) must be strictly below the configured threshold
        - higher validation R2 preferred
        - smaller size / lower training time / lower prediction time preferred
Step 4  Select the champion automatically and write reports/model_selection.json.
Step 5  Write the small files the Streamlit app needs (models/input_schema.json,
        models/model_info.json) using TRAINING data only.

The test set is NEVER read here. Final evaluation happens in model_evaluation.py.
"""
from pathlib import Path
import json
import os
import shutil
import time
import warnings

# Set before importing scikit-learn/joblib components.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import yaml

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

X_TRAIN_PATH = Path("data/processed/X_train.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
SELECTION_PATH = REPORTS_DIR / "model_selection.json"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
COMPARISON_MD_PATH = REPORTS_DIR / "model_comparison.md"
SCHEMA_PATH = MODELS_DIR / "input_schema.json"
INFO_PATH = MODELS_DIR / "model_info.json"
TARGET = "mental_tiredness_score"

MODEL_NAMES = [
    "Ridge",
    "KNN",
    "DecisionTree",
    "RandomForest",
    "GradientBoosting",
    "HistGradientBoosting",
]
DISPLAY_NAMES = {
    "Ridge": "Ridge Regression",
    "KNN": "KNN",
    "DecisionTree": "Decision Tree",
    "RandomForest": "Random Forest",
    "GradientBoosting": "Gradient Boosting",
    "HistGradientBoosting": "Hist Gradient Boosting",
}


# --------------------------------------------------------------------------
# Column groups: numeric columns are scaled, text columns are one-hot encoded
# --------------------------------------------------------------------------
def column_groups(X):
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    numerical = [c for c in X.columns if c not in categorical]
    return numerical, categorical


# --------------------------------------------------------------------------
# Search space / pipeline construction
# --------------------------------------------------------------------------
def suggest_params(model_name, trial):
    scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])

    if model_name == "Ridge":
        params = {"alpha": trial.suggest_float("alpha", 1e-3, 1e2, log=True)}
    elif model_name == "KNN":
        params = {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 31, step=2),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "p": trial.suggest_int("p", 1, 2),
        }
    elif model_name == "DecisionTree":
        params = {
            "criterion": trial.suggest_categorical("criterion", ["squared_error", "friedman_mse"]),
            "max_depth": trial.suggest_int("max_depth", 2, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features": trial.suggest_categorical("max_features", [None, "sqrt", "log2"]),
        }
    elif model_name == "RandomForest":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
            "max_depth": trial.suggest_int("max_depth", 5, 25),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
        }
    elif model_name == "GradientBoosting":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
    elif model_name == "HistGradientBoosting":
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "max_iter": trial.suggest_int("max_iter", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 100),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 10.0, log=True),
        }
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return scaler_type, params


def build_pipeline(model_name, params, scaler_type, numerical, categorical, random_state):
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()

    if model_name == "Ridge":
        estimator = Ridge(**params)
    elif model_name == "KNN":
        estimator = KNeighborsRegressor(**params)
    elif model_name == "DecisionTree":
        estimator = DecisionTreeRegressor(**params, random_state=random_state)
    elif model_name == "RandomForest":
        estimator = RandomForestRegressor(**params, random_state=random_state, n_jobs=-1)
    elif model_name == "GradientBoosting":
        estimator = GradientBoostingRegressor(**params, random_state=random_state)
    elif model_name == "HistGradientBoosting":
        estimator = HistGradientBoostingRegressor(**params, random_state=random_state)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    preprocessor = ColumnTransformer(
        [
            ("num", scaler, numerical),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )
    # ONE object = preprocessing + model, so the app can feed it raw columns.
    return Pipeline([("Preprocessor", preprocessor), ("Model", estimator)])


# --------------------------------------------------------------------------
# Step 2: criteria measurement helpers
# --------------------------------------------------------------------------
def fit_with_timing(make_pipeline, X, y, repeats):
    """Fit the final pipeline `repeats` times; return last fitted model and
    the median wall-clock fit time in seconds."""
    times = []
    pipeline = None
    for _ in range(max(1, repeats)):
        pipeline = make_pipeline()
        start = time.perf_counter()
        pipeline.fit(X, y)
        times.append(time.perf_counter() - start)
    return pipeline, float(np.median(times))


def measure_prediction_ms(model, X, n_samples, repeats, seed):
    """Median latency (ms) of ONE single-row prediction.

    Uses rows from the TRAINING data only; the test set is never touched.
    """
    sample = X.sample(n=min(n_samples, len(X)), random_state=seed)
    rows = [sample.iloc[[i]] for i in range(len(sample))]

    for row in rows[:3]:  # warm-up (lazy init, caches)
        model.predict(row)

    per_repeat_ms = []
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        for row in rows:
            model.predict(row)
        per_repeat_ms.append((time.perf_counter() - start) / len(rows) * 1000.0)
    return float(np.median(per_repeat_ms))


def file_size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)


# --------------------------------------------------------------------------
# Step 3 + 4: selection logic
# --------------------------------------------------------------------------
def _normalise(values):
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-12:
        return {k: 0.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def select_champion(results, cfg):
    """Apply the selection rules. Mutates `results` with eligibility/status
    fields and returns (champion_name, explanation, fallback_used, ranked)."""
    gap_limit = float(cfg["max_r2_gap_pct"])
    tolerance = float(cfg["r2_tolerance_pct"])
    weights = cfg["weights"]

    # Rule 1: gap must be STRICTLY below the limit.
    for r in results.values():
        r["eligible"] = bool(r["r2_gap_pct"] < gap_limit)

    eligible = {n: r for n, r in results.items() if r["eligible"]}
    fallback_used = False

    if not eligible:
        mode = cfg.get("fallback_if_none_eligible", "smallest_gap")
        if mode == "error":
            raise RuntimeError(
                f"No model has an R2 gap strictly below {gap_limit} pp."
            )
        warnings.warn("No eligible model; falling back to smallest R2 gap.")
        fallback_used = True
        eligible = {n: r for n, r in results.items()}

    # Rule 2: validation R2 first. Models within `tolerance` pp of the
    # best validation R2 are finalists.
    best_val = max(r["validation_r2_pct"] for r in eligible.values())
    if fallback_used:
        smallest_gap = min(r["r2_gap_pct"] for r in eligible.values())
        finalists = {
            n: r for n, r in eligible.items()
            if r["r2_gap_pct"] - smallest_gap < 1e-9
        }
    else:
        finalists = {
            n: r for n, r in eligible.items()
            if best_val - r["validation_r2_pct"] <= tolerance + 1e-9
        }

    # Rules 3-5: smaller size, lower training time, lower prediction time.
    norm_size = _normalise({n: r["model_size_mb"] for n, r in finalists.items()})
    norm_train = _normalise({n: r["training_time_seconds"] for n, r in finalists.items()})
    norm_pred = _normalise({n: r["prediction_time_ms"] for n, r in finalists.items()})

    for n, r in finalists.items():
        r["selection_cost"] = float(
            weights["model_size_mb"] * norm_size[n]
            + weights["training_time_seconds"] * norm_train[n]
            + weights["prediction_time_ms"] * norm_pred[n]
        )

    # Lowest cost wins; ties -> higher validation R2 -> name (deterministic).
    ranked = sorted(
        finalists,
        key=lambda n: (
            round(finalists[n]["selection_cost"], 12),
            -finalists[n]["validation_r2_pct"],
            n,
        ),
    )
    champion = ranked[0]

    for n, r in results.items():
        if n == champion:
            r["status"] = "champion"
        elif n in finalists:
            r["status"] = "finalist_runner_up"
        elif r["eligible"]:
            r["status"] = "eligible_but_below_r2_tolerance"
        else:
            r["status"] = f"rejected_r2_gap_>={gap_limit}pp"

    for rank, n in enumerate(ranked, start=1):
        results[n]["finalist_rank"] = rank

    gap_text = (
        "no model met the gap rule, so smallest gap was used"
        if fallback_used
        else f"passed gap rule (< {gap_limit} pp)"
    )
    explanation = (
        f"{DISPLAY_NAMES[champion]} selected: {gap_text}; "
        f"{len(finalists)} finalist(s) within {tolerance} pp of best validation "
        f"R2 ({best_val:.2f}%); lowest weighted size/train-time/predict-time cost."
    )
    return champion, explanation, fallback_used, ranked


def write_comparison_reports(results, champion):
    rows = []
    for name in MODEL_NAMES:
        r = results[name]
        rows.append({
            "Model": DISPLAY_NAMES[name],
            "Size MB": round(r["model_size_mb"], 4),
            "Train time s": round(r["training_time_seconds"], 4),
            "Predict ms": round(r["prediction_time_ms"], 4),
            "Train R2 %": round(r["training_r2_pct"], 2),
            "Val R2 %": round(r["validation_r2_pct"], 2),
            "Gap pp": round(r["r2_gap_pct"], 2),
            "Val RMSE": round(r["validation_rmse"], 4),
            "Eligible": "Yes" if r["eligible"] else "No",
            "Status": r["status"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(COMPARISON_CSV_PATH, index=False)

    header = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.values]
    md = "\n".join(
        ["# Model Comparison", "", header, sep, *body, "",
         f"**Champion:** {DISPLAY_NAMES[champion]}", ""]
    )
    COMPARISON_MD_PATH.write_text(md, encoding="utf-8")
    return df


def write_app_assets(X_train, y_train, champion, champ):
    """Files the Streamlit app reads. Built from TRAINING data only."""
    schema = {}
    for col in X_train.columns:
        if X_train[col].dtype == "object" or not pd.api.types.is_numeric_dtype(X_train[col]):
            schema[col] = {
                "type": "categorical",
                "options": sorted(X_train[col].dropna().astype(str).unique().tolist()),
            }
        else:
            schema[col] = {
                "type": "numeric",
                "min": float(X_train[col].min()),
                "max": float(X_train[col].max()),
                "default": float(X_train[col].median()),
                "integer": bool(pd.api.types.is_integer_dtype(X_train[col])),
            }
    with open(SCHEMA_PATH, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=4)

    info = {
        "model_name": champion,
        "display_name": DISPLAY_NAMES[champion],
        "validation_r2_pct": champ["validation_r2_pct"],
        "validation_rmse": champ["validation_rmse"],
        "target_min": float(y_train.min()),
        "target_max": float(y_train.max()),
        "target_mean": float(y_train.mean()),
    }
    with open(INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=4)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    sel_cfg = config["selection"]
    meas_cfg = config["measurement"]
    gap_limit = float(sel_cfg["max_r2_gap_pct"])
    use_penalty = bool(sel_cfg.get("gap_penalty_in_search", True))
    penalty_weight = float(sel_cfg.get("gap_penalty_weight", 1.0))

    X_train = pd.read_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH)[TARGET].astype(float)
    numerical, categorical = column_groups(X_train)
    print(f"Numerical columns ({len(numerical)}): {numerical}")
    print(f"Categorical columns ({len(categorical)}): {categorical}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    random_state = int(config["random_state"])
    cv_folds = int(config["cv_folds"])
    n_trials = int(config["n_trials"])

    mlflow.set_experiment(config["experiment_name"])

    results = {}

    # ---------------- Step 1 + 2: train all six models, measure criteria ----
    for model_name in MODEL_NAMES:
        print(f"\n--- Optimizing {model_name} ---")

        with mlflow.start_run(run_name=model_name):
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("n_trials", n_trials)
            mlflow.log_param("cv_folds", cv_folds)
            mlflow.log_param("random_state", random_state)
            mlflow.log_param("max_r2_gap_pct", gap_limit)

            def objective(trial):
                scaler_type, model_params = suggest_params(model_name, trial)
                candidate = build_pipeline(
                    model_name, model_params, scaler_type, numerical, categorical, random_state
                )
                cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
                cv_result = cross_validate(
                    candidate, X_train, y_train,
                    scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"},
                    cv=cv, n_jobs=1, return_train_score=True,
                )
                val_r2 = float(cv_result["test_r2"].mean())
                train_r2 = float(cv_result["train_r2"].mean())
                val_rmse = float(-cv_result["test_rmse"].mean())
                gap_pct = (train_r2 - val_r2) * 100.0

                # Steer the search away from overfit configurations.
                objective_value = val_r2
                if use_penalty and gap_pct >= gap_limit:
                    objective_value -= penalty_weight * (gap_pct - gap_limit + 1.0) / 100.0

                trial.set_user_attr("cv_validation_r2", val_r2)
                trial.set_user_attr("cv_validation_rmse", val_rmse)

                with mlflow.start_run(
                    run_name=f"{model_name}_trial_{trial.number}", nested=True
                ):
                    mlflow.log_param("scaler_type", scaler_type)
                    mlflow.log_params(model_params)
                    mlflow.log_metric("cv_r2", val_r2)
                    mlflow.log_metric("cv_train_r2", train_r2)
                    mlflow.log_metric("cv_rmse", val_rmse)
                    mlflow.log_metric("cv_gap_pct", gap_pct)
                    mlflow.log_metric("objective_value", float(objective_value))

                return float(objective_value)

            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=random_state),
            )
            search_start = time.time()
            study.optimize(objective, n_trials=n_trials)
            search_time = time.time() - search_start

            best_scaler = study.best_params["scaler_type"]
            best_model_params = {
                k: v for k, v in study.best_params.items() if k != "scaler_type"
            }
            best_cv_val_r2 = float(study.best_trial.user_attrs["cv_validation_r2"])
            best_cv_val_rmse = float(study.best_trial.user_attrs["cv_validation_rmse"])

            # Final model on the full training set, timed.
            final_pipeline, train_time = fit_with_timing(
                lambda: build_pipeline(
                    model_name, best_model_params, best_scaler,
                    numerical, categorical, random_state,
                ),
                X_train, y_train,
                int(meas_cfg["training_time_repeats"]),
            )

            model_path = MODELS_DIR / f"{model_name}.pkl"
            joblib.dump(final_pipeline, model_path)
            size_mb = file_size_mb(model_path)

            # Training R2: final model on the data it was fitted on.
            train_r2_pct = 100.0 * float(r2_score(y_train, final_pipeline.predict(X_train)))
            # Validation R2: K-fold CV R2 of the best config.
            val_r2_pct = 100.0 * best_cv_val_r2
            gap_pct = train_r2_pct - val_r2_pct

            pred_ms = measure_prediction_ms(
                final_pipeline, X_train,
                int(meas_cfg["prediction_n_samples"]),
                int(meas_cfg["prediction_repeats"]),
                random_state,
            )

            mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
            mlflow.log_metrics({
                "best_cv_r2": best_cv_val_r2,
                "best_cv_rmse": best_cv_val_rmse,
                "training_r2_pct": train_r2_pct,
                "validation_r2_pct": val_r2_pct,
                "r2_gap_pct": gap_pct,
                "model_size_mb": size_mb,
                "training_time_seconds": train_time,
                "prediction_time_ms": pred_ms,
                "search_time_seconds": float(search_time),
            })
            mlflow.log_artifact(str(model_path), artifact_path="models")
            mlflow.sklearn.log_model(
                final_pipeline,
                name=f"{model_name}_mental_tiredness_model",
                serialization_format="cloudpickle",  # skops rejects tree models / KDTree
            )

            results[model_name] = {
                "best_params": study.best_params,
                "model_size_mb": float(size_mb),
                "training_time_seconds": float(train_time),
                "prediction_time_ms": float(pred_ms),
                "training_r2_pct": float(train_r2_pct),
                "validation_r2_pct": float(val_r2_pct),
                "r2_gap_pct": float(gap_pct),
                "validation_rmse": float(best_cv_val_rmse),
                "search_time_seconds": float(search_time),
                "model_path": str(model_path).replace("\\", "/"),
            }

            print(
                f"{model_name}: val_R2={val_r2_pct:.2f}% train_R2={train_r2_pct:.2f}% "
                f"gap={gap_pct:.2f}pp size={size_mb:.3f}MB "
                f"fit={train_time:.3f}s predict={pred_ms:.3f}ms"
            )

    # ---------------- Step 3 + 4: rules and automatic champion ------------
    champion, explanation, fallback_used, ranked = select_champion(results, sel_cfg)

    champion_path = MODELS_DIR / "model.pkl"
    shutil.copy2(MODELS_DIR / f"{champion}.pkl", champion_path)

    champ = results[champion]
    selection = dict(results)  # per-model entries stay at top level
    selection["champion"] = {
        # Keys read by model_evaluation.py:
        "model_name": champion,
        "best_cv_r2": champ["validation_r2_pct"] / 100.0,
        "display_name": DISPLAY_NAMES[champion],
        "criteria": {
            "model_size_mb": champ["model_size_mb"],
            "training_time_seconds": champ["training_time_seconds"],
            "prediction_time_ms": champ["prediction_time_ms"],
            "training_r2_pct": champ["training_r2_pct"],
            "validation_r2_pct": champ["validation_r2_pct"],
            "r2_gap_pct": champ["r2_gap_pct"],
            "validation_rmse": champ["validation_rmse"],
        },
        "explanation": explanation,
    }
    selection["champion_model_path"] = str(champion_path).replace("\\", "/")
    selection["selection_policy"] = {
        "max_r2_gap_pct (strictly below)": gap_limit,
        "r2_tolerance_pct": float(sel_cfg["r2_tolerance_pct"]),
        "weights": sel_cfg["weights"],
        "fallback_used": fallback_used,
        "finalist_ranking": ranked,
        "selection_data": "training data only (CV validation); test set untouched",
    }

    with open(SELECTION_PATH, "w", encoding="utf-8") as file:
        json.dump(selection, file, indent=4)

    write_app_assets(X_train, y_train, champion, champ)
    comparison = write_comparison_reports(results, champion)

    with mlflow.start_run(run_name="champion_selection"):
        mlflow.log_param("champion_model", champion)
        mlflow.log_param("fallback_used", fallback_used)
        mlflow.log_metrics({
            "champion_validation_r2_pct": champ["validation_r2_pct"],
            "champion_r2_gap_pct": champ["r2_gap_pct"],
            "champion_validation_rmse": champ["validation_rmse"],
            "champion_model_size_mb": champ["model_size_mb"],
            "champion_training_time_seconds": champ["training_time_seconds"],
            "champion_prediction_time_ms": champ["prediction_time_ms"],
        })
        mlflow.log_artifact(str(SELECTION_PATH))
        mlflow.log_artifact(str(COMPARISON_CSV_PATH))
        mlflow.log_artifact(str(COMPARISON_MD_PATH))

    print("\n=== Model comparison ===")
    print(comparison.drop(columns=["Status"]).to_string(index=False))
    print(f"\nChampion: {DISPLAY_NAMES[champion]}")
    print(explanation)
    print(f"Champion model saved to: {champion_path}")
    print(f"App files saved to: {SCHEMA_PATH} and {INFO_PATH}")
    print(f"Selection details: {SELECTION_PATH}")
    print(f"Comparison report: {COMPARISON_CSV_PATH} / {COMPARISON_MD_PATH}")


if __name__ == "__main__":
    main()
