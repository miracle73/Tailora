"""Run Tailora against a labelled image manifest and aggregate errors."""
from pathlib import Path
import pandas as pd
from .vision import estimate


def run_manifest(csv_path: str | Path, output_csv: str | Path) -> pd.DataFrame:
    manifest = pd.read_csv(csv_path)
    rows = []
    for row in manifest.itertuples(index=False):
        data = Path(row.image_path).read_bytes()
        result = estimate([(data, row.content_type)], float(row.wearer_height_cm), row.photo_style, row.garment_type,
                          getattr(row, "marker_size_cm", None), apply_statistical_correction=False)
        predicted = {m["name"]: m["value_cm"] for m in result["measurements"]}
        rows.append({"sample_id": row.sample_id,
            "predicted_chest_cm": predicted.get("Chest circumference"), "actual_chest_cm": row.actual_chest_cm,
            "predicted_sleeve_cm": predicted.get("Sleeve length"), "actual_sleeve_cm": row.actual_sleeve_cm,
            "predicted_length_cm": predicted.get("Garment length"), "actual_length_cm": row.actual_length_cm,
            "quality_score": result["quality_score"], "source_url": row.source_url})
    output = pd.DataFrame(rows); output.to_csv(output_csv, index=False); return output


def aggregate_errors(results: pd.DataFrame) -> dict:
    report = {"sample_count": len(results), "measurements": {}}
    for name in ("chest", "sleeve", "length"):
        clean = results[[f"predicted_{name}_cm", f"actual_{name}_cm"]].dropna()
        errors = clean.iloc[:,0] - clean.iloc[:,1]
        report["measurements"][name] = {"count": len(clean), "mae_cm": round(errors.abs().mean(),2),
            "rmse_cm": round((errors.pow(2).mean())**.5,2), "bias_cm": round(errors.mean(),2)}
    return report
