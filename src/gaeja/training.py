"""Chronological model selection, out-of-time evaluation, and MLflow registration."""

import hashlib
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from gaeja.features import model_columns
from gaeja.storage import utc, write_json, write_parquet

EXPERIMENT = "zurich-670-next-hour"
MODEL_NAME = "gaeja-zurich-670-next-hour"
BASELINES = ["flow_latest_available", "flow_lag_168"]
CANDIDATES = (7, 15)
MIN_TRAIN = 168
MIN_EVAL = 24


def _fit(rows, columns, leaves):
    model = HistGradientBoostingRegressor(
        max_iter=100, max_leaf_nodes=leaves, random_state=42, early_stopping=False
    )
    return model.fit(rows[columns], rows.label)


def _predict(model, rows, columns):
    return np.maximum(0, model.predict(rows[columns]))


def _window(rows):
    return {"rows": len(rows), "start": rows.target_time.min(), "end": rows.target_time.max()}


def _ablation(train, holdout, leaves):
    train = train.dropna(subset=["gtfs_arrivals"])
    holdout = holdout.dropna(subset=["gtfs_arrivals"])
    result = {"training_rows": len(train), "holdout_rows": len(holdout)}
    if len(train) < MIN_TRAIN or len(holdout) < MIN_EVAL:
        return {**result, "status": "insufficient point-in-time GTFS coverage"}
    scores = {}
    for use_gtfs in (False, True):
        columns = model_columns(train, gtfs=use_gtfs)
        model = _fit(train, columns, leaves)
        key = "with_gtfs" if use_gtfs else "without_gtfs"
        scores[key] = float(mean_absolute_error(holdout.label, _predict(model, holdout, columns)))
    return {
        **result,
        "status": "complete",
        "mae": scores,
        "delta_mae": scores["with_gtfs"] - scores["without_gtfs"],
    }


def _evaluate(frame, split, as_of):
    if frame.empty or not frame.availability_mode.eq("assumed_delay").all():
        raise ValueError("Training requires a nonempty MS2 historical feature snapshot")
    if (
        frame.target_time.duplicated().any()
        or frame.target_time.isna().any()
        or not frame.decision_at.eq(frame.target_time - pd.Timedelta(minutes=10)).all()
        or not frame.assumed_delay_minutes.ge(0).all()
        or frame.assumed_delay_minutes.nunique() != 1
    ):
        raise ValueError("Expected unique targets, fixed decision cutoffs and one historical delay")
    if split != split.floor("h") or split >= as_of:
        raise ValueError("--split must be an exact hour earlier than --as-of")
    rows = frame.sort_values("target_time").dropna(subset=["label", *BASELINES]).copy()
    rows["label_ready"] = rows.target_time + pd.to_timedelta(
        rows.assumed_delay_minutes + 60, unit="m"
    )
    cutoff = split - pd.Timedelta(minutes=10)
    validation_start = split - pd.Timedelta(days=7)
    selection = rows[rows.label_ready <= validation_start - pd.Timedelta(minutes=10)]
    train = rows[rows.label_ready <= cutoff]
    validation = train[train.target_time >= validation_start]
    holdout = rows[(rows.target_time >= split) & (rows.label_ready <= as_of)]
    if len(selection) < MIN_TRAIN or min(len(validation), len(holdout)) < MIN_EVAL:
        raise ValueError(
            "Need at least 168 selection-fit, 24 validation and 24 mature holdout hours"
        )

    columns = model_columns(selection)
    validation_mae = {
        leaves: float(
            mean_absolute_error(
                validation.label, _predict(_fit(selection, columns, leaves), validation, columns)
            )
        )
        for leaves in CANDIDATES
    }
    leaves = min(CANDIDATES, key=lambda n: (validation_mae[n], n))
    columns = model_columns(train)
    model = _fit(train, columns, leaves)
    prediction = _predict(model, holdout, columns)
    scores = {
        "model": float(mean_absolute_error(holdout.label, prediction)),
        "persistence": float(mean_absolute_error(holdout.label, holdout.flow_latest_available)),
        "weekly": float(mean_absolute_error(holdout.label, holdout.flow_lag_168)),
    }
    threshold = 0.9 * min(scores["persistence"], scores["weekly"])
    report = {
        "as_of": as_of,
        "split": split,
        "training_cutoff": cutoff,
        "validation_start": validation_start,
        "assumed_delay_minutes": int(frame.assumed_delay_minutes.iloc[0]),
        "selection_fit": _window(selection),
        "validation": _window(validation),
        "training": _window(train),
        "holdout": _window(holdout),
        "validation_mae_by_max_leaf_nodes": validation_mae,
        "model_parameters": model.get_params(),
        "feature_columns": columns,
        "holdout_mae": scores,
        "success_threshold_mae": threshold,
        "success": scores["model"] <= threshold,
        "gtfs_ablation": _ablation(train, holdout, leaves),
        "availability_caveat": (
            "Historical count availability is assumed; the source may include later revisions. "
            "GTFS features require recorded point-in-time feed availability."
        ),
    }
    predictions = holdout[["target_time", "label", *BASELINES]].assign(prediction=prediction)
    return report, predictions, model


def train(root: Path, *, split=None, as_of=None, features: Path | None = None) -> dict:
    as_of = utc(as_of)
    split = utc(split) if split is not None else as_of.floor("h") - pd.Timedelta(days=7)
    source = features if features is not None else root / "features.parquet"
    raw = source.read_bytes()
    report, predictions, model = _evaluate(pd.read_parquet(io.BytesIO(raw)), split, as_of)
    digest = hashlib.sha256(raw).hexdigest()

    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    registry = (root / "training").resolve()
    registry.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{(registry / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(
            EXPERIMENT, artifact_location=(registry / "artifacts").as_uri()
        )
    )
    with mlflow.start_run(experiment_id=experiment_id) as run:
        mlflow.log_params(
            {
                **report["model_parameters"],
                "features_sha256": digest,
                "split": split.isoformat(),
                "as_of": as_of.isoformat(),
                "assumed_delay_minutes": report["assumed_delay_minutes"],
            }
        )
        ablation = report["gtfs_ablation"]
        mlflow.set_tag("gtfs_ablation", ablation["status"])
        mlflow.log_metrics(
            {
                **{f"holdout_mae_{k}": v for k, v in report["holdout_mae"].items()},
                **{
                    f"validation_mae_leaves_{k}": v
                    for k, v in report["validation_mae_by_max_leaf_nodes"].items()
                },
                **{f"gtfs_mae_{k}": v for k, v in ablation.get("mae", {}).items()},
            }
        )
        columns = report["feature_columns"]
        signature = infer_signature(
            # Float inputs permit missing calendar and lag values during inference.
            pd.DataFrame({column: pd.Series(dtype="float64") for column in columns}),
            predictions.prediction.to_numpy(),
        )
        logged = mlflow.sklearn.log_model(
            model,
            name="forecast",
            signature=signature,
            # This allowlist applies to the histogram trees fitted in this process.
            skops_trusted_types=["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"],
            pip_requirements=[
                f"{p}=={_package_version(p)}"
                for p in ("mlflow", "numpy", "pandas", "scikit-learn", "skops")
            ],
        )
        version = mlflow.register_model(logged.model_uri, MODEL_NAME)
        report.update(
            {
                "features_sha256": digest,
                "feature_file": source.name,
                "run_id": run.info.run_id,
                "model_name": MODEL_NAME,
                "model_version": version.version,
            }
        )
        path = registry / "runs" / run.info.run_id
        write_json(report, path / "report.json")
        write_parquet(predictions, path / "holdout_predictions.parquet")
        mlflow.log_artifacts(str(path))
    client.set_registered_model_alias(MODEL_NAME, "candidate", version.version)
    write_json(report, registry / "latest.json")
    return report


def _package_version(name):
    from importlib.metadata import version

    return version(name)
