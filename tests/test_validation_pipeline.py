import pandas as pd
from app.validation_pipeline import validate_and_train, apply_calibration


def test_validation_pipeline_uses_holdout_predictions(tmp_path):
    rows = 20
    data = {}
    for name in ("chest", "waist", "shoulder", "sleeve", "length"):
        actual = [70 + i * 2 for i in range(rows)]
        data[f"actual_{name}_cm"] = actual
        data[f"predicted_{name}_cm"] = [v * 1.1 + 3 for v in actual]
    path = tmp_path / "labels.csv"; pd.DataFrame(data).to_csv(path, index=False)
    report = validate_and_train(path, tmp_path / "out")
    assert report["measurements"]["chest"]["holdout_mae_cm"] < report["measurements"]["chest"]["raw_mae_cm"]
    corrected = apply_calibration("chest", 113, tmp_path / "out" / "measurement_calibrators.joblib")
    assert 99 < corrected < 101


def test_missing_measurement_model_returns_original(tmp_path):
    import joblib
    path = tmp_path / "models.joblib"; joblib.dump({}, path)
    assert apply_calibration("chest", 101.2, path) == 101.2
