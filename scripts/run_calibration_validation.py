"""Train calibration on labelled garments and evaluate an unseen holdout split."""
from pathlib import Path
import argparse
import json
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
from app.benchmark import aggregate_errors
from app.validation_pipeline import validate_and_train
from app.vision import estimate


ROOT = Path(__file__).parents[1]


def _predict_rows(labelled: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in labelled.itertuples(index=False):
        image_path = ROOT / row.image_path if not Path(row.image_path).is_absolute() else Path(row.image_path)
        result = estimate(
            [(image_path.read_bytes(), row.content_type)],
            float(row.wearer_height_cm),
            row.photo_style,
            row.garment_type,
            None if pd.isna(row.marker_size_cm) else float(row.marker_size_cm),
            apply_statistical_correction=False,
        )
        predicted = {m["name"]: m["value_cm"] for m in result["measurements"]}
        rows.append({
            "sample_id": row.sample_id,
            "garment_type": row.garment_type,
            "split": row.split,
            "predicted_chest_cm": predicted.get("Chest circumference"),
            "actual_chest_cm": row.actual_chest_cm,
            "predicted_waist_cm": predicted.get("Waist circumference"),
            "actual_waist_cm": row.actual_waist_cm,
            "predicted_shoulder_cm": predicted.get("Shoulder width"),
            "actual_shoulder_cm": row.actual_shoulder_cm,
            "predicted_sleeve_cm": predicted.get("Sleeve length"),
            "actual_sleeve_cm": row.actual_sleeve_cm,
            "predicted_length_cm": predicted.get("Garment length"),
            "actual_length_cm": row.actual_length_cm,
            "quality_score": result["quality_score"],
            "measurement_confidence_score": result["measurement_confidence_score"],
            "segmentation_provider": result["segmentation_provider"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default=ROOT / "validation_samples" / "tape_measured_garments.csv")
    parser.add_argument("--output-dir", default=ROOT / "validation_samples" / "calibration")
    args = parser.parse_args()

    labels_path = Path(args.labels)
    if not labels_path.exists():
        raise SystemExit(f"Missing labelled dataset: {labels_path}")
    labels = pd.read_csv(labels_path)
    required = {"sample_id", "image_path", "content_type", "garment_type", "photo_style", "wearer_height_cm", "split"}
    missing = sorted(required - set(labels.columns))
    if missing:
        raise SystemExit(f"Missing required columns: {', '.join(missing)}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = _predict_rows(labels)
    predictions.to_csv(output_dir / "labelled_predictions.csv", index=False)

    train = predictions[predictions.split == "train"]
    holdout = predictions[predictions.split == "holdout"]
    train_path = output_dir / "train_predictions.csv"
    train.to_csv(train_path, index=False)
    train_report = validate_and_train(train_path, output_dir)
    holdout_report = aggregate_errors(holdout) if len(holdout) else {"sample_count": 0, "measurements": {}}
    report = {
        "label_count": len(labels),
        "train_count": len(train),
        "holdout_count": len(holdout),
        "train_report": train_report,
        "unseen_holdout_report": holdout_report,
    }
    (output_dir / "calibration_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
