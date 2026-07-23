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


def validate_and_train(csv_path: str | Path, output_dir: str | Path) -> dict:
    frame = pd.read_csv(csv_path)
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    report = {"rows": len(frame), "measurements": {}, "method": "5-fold out-of-fold Huber regression"}
    models = {}
    for name in MEASUREMENTS:
        pred_col, actual_col = f"predicted_{name}_cm", f"actual_{name}_cm"
        if pred_col not in frame or actual_col not in frame: continue
        clean = frame[[pred_col, actual_col]].dropna()
        if len(clean) < 10: continue
        x = clean[[pred_col]].to_numpy(); y = clean[actual_col].to_numpy()
        folds = KFold(n_splits=min(5, len(clean)), shuffle=True, random_state=42)
        model = HuberRegressor()
        calibrated = cross_val_predict(model, x, y, cv=folds)
        model.fit(x, y); models[name] = model
        raw = x[:, 0]
        report["measurements"][name] = {
            "count": len(clean),
            "raw_mae_cm": round(mean_absolute_error(y, raw), 3),
            "raw_rmse_cm": round(mean_squared_error(y, raw) ** .5, 3),
            "holdout_mae_cm": round(mean_absolute_error(y, calibrated), 3),
            "holdout_rmse_cm": round(mean_squared_error(y, calibrated) ** .5, 3),
            "bias_cm": round(float(np.mean(raw - y)), 3),
        }
    joblib.dump(models, output / "measurement_calibrators.joblib")
    (output / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def apply_calibration(measurement: str, value_cm: float, model_path: str | Path) -> float:
    models = joblib.load(model_path)
    model = models.get(measurement)
    return round(float(model.predict([[value_cm]])[0]), 1) if model else value_cm
