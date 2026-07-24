"""Reproducible holdout validation and correction-model training."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict


MEASUREMENTS = ("chest", "waist", "shoulder", "sleeve", "length")
MIN_ROWS_PER_MODEL = 10


def validate_and_train(csv_path: str | Path, output_dir: str | Path) -> dict:
    frame = pd.read_csv(csv_path)
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    report = {"rows": len(frame), "measurements": {}, "method": "5-fold out-of-fold Huber regression"}
    models = {}
    for name in MEASUREMENTS:
        pred_col, actual_col = f"predicted_{name}_cm", f"actual_{name}_cm"
        if pred_col not in frame or actual_col not in frame: continue
        clean = frame[[pred_col, actual_col] + (["garment_type"] if "garment_type" in frame else [])].dropna()
        if len(clean) < MIN_ROWS_PER_MODEL: continue
        metric_report, model = _fit_measurement(clean, pred_col, actual_col)
        models[name] = {"global": model, "by_type": {}}
        report["measurements"][name] = {**metric_report, "by_type": {}}
        if "garment_type" in clean:
            for garment_type, group in clean.groupby("garment_type"):
                if len(group) < MIN_ROWS_PER_MODEL:
                    continue
                type_report, type_model = _fit_measurement(group, pred_col, actual_col)
                models[name]["by_type"][str(garment_type)] = type_model
                report["measurements"][name]["by_type"][str(garment_type)] = type_report
    joblib.dump(models, output / "measurement_calibrators.joblib")
    (output / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def apply_calibration(measurement: str, value_cm: float, model_path: str | Path) -> float:
    models = joblib.load(model_path)
    entry = models.get(measurement)
    model = entry.get("global") if isinstance(entry, dict) else entry
    return round(float(model.predict([[value_cm]])[0]), 1) if model else value_cm


def apply_type_calibration(measurement: str, value_cm: float, garment_type: str, model_path: str | Path) -> float:
    models = joblib.load(model_path)
    entry = models.get(measurement)
    if not isinstance(entry, dict):
        model = entry
    else:
        model = entry.get("by_type", {}).get(garment_type) or entry.get("global")
    return round(float(model.predict([[value_cm]])[0]), 1) if model else value_cm


def _fit_measurement(frame: pd.DataFrame, pred_col: str, actual_col: str) -> tuple[dict, HuberRegressor]:
    x = frame[[pred_col]].to_numpy(); y = frame[actual_col].to_numpy()
    folds = KFold(n_splits=min(5, len(frame)), shuffle=True, random_state=42)
    model = HuberRegressor()
    calibrated = cross_val_predict(model, x, y, cv=folds)
    model.fit(x, y)
    raw = x[:, 0]
    return {
        "count": len(frame),
        "raw_mae_cm": round(mean_absolute_error(y, raw), 3),
        "raw_rmse_cm": round(mean_squared_error(y, raw) ** .5, 3),
        "holdout_mae_cm": round(mean_absolute_error(y, calibrated), 3),
        "holdout_rmse_cm": round(mean_squared_error(y, calibrated) ** .5, 3),
        "bias_cm": round(float(np.mean(raw - y)), 3),
    }, model
