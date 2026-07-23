from pathlib import Path
import sys
import pandas as pd
from sklearn.metrics import mean_absolute_error
sys.path.insert(0, str(Path(__file__).parents[1]))
from app.vision import estimate

root = Path(__file__).parents[1]
manifest = pd.read_csv(root / "validation_samples/seller_benchmark.csv").set_index("sample_id")
holdout = pd.read_csv(root / "validation_samples/strict_holdout_samples.csv")
rows = []
for sample_id in holdout.sample_id:
    item = manifest.loc[sample_id]
    image = (root / "validation_samples/images" / f"{sample_id}.webp").read_bytes()
    result = estimate([(image, "image/webp")], 175, "flat", item.garment_type,
                      apply_statistical_correction=False)
    pred = {m["name"]:m["value_cm"] for m in result["measurements"]}
    scale = item.shoulder_in * 2.54 / pred["Shoulder width"]
    rows.append({"sample_id":sample_id,
        "predicted_chest_cm":pred["Chest circumference"]*scale,"actual_chest_cm":item.chest_pit_to_pit_in*5.08,
        "predicted_sleeve_cm":pred["Sleeve length"]*scale,"actual_sleeve_cm":item.sleeve_in*2.54,
        "predicted_length_cm":pred["Garment length"]*scale,"actual_length_cm":item.length_in*2.54,
        "chest_method":result["chest_method"],"sleeve_method":result["sleeve_method"],"length_method":result["length_method"]})
out = pd.DataFrame(rows); out.to_csv(root / "validation_samples/retested_holdout.csv", index=False)
for name in ("chest","sleeve","length"):
    print(name, round(mean_absolute_error(out[f"actual_{name}_cm"], out[f"predicted_{name}_cm"]),2))
print(out[["sample_id","chest_method","sleeve_method","length_method"]].to_string(index=False))
