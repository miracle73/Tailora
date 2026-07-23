"""Download public listing photos and benchmark against seller measurements."""
from pathlib import Path
import json, os, re, sys
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parents[1]))
from app.vision import estimate
from app.benchmark import aggregate_errors

ROOT = Path(__file__).parents[1]
MANIFEST = ROOT / "validation_samples" / "seller_benchmark.csv"
IMAGE_DIR = ROOT / "validation_samples" / "images"


def og_image(url: str) -> str:
    html = requests.get(url, headers={"User-Agent":"Mozilla/5.0"}, timeout=30).text
    match = re.search(r'<meta[^>]+(?:property|name)=["\']og:image["\'][^>]+content=["\']([^"\']+)', html, re.I)
    if not match:
        match = re.search(r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:property|name)=["\']og:image', html, re.I)
    if not match: raise ValueError("No listing image found")
    return match.group(1).replace("&amp;", "&")


def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    result_path = Path(os.getenv(
        "BENCHMARK_RESULT_PATH",
        ROOT / "validation_samples" / "seller_benchmark_results.csv",
    ))
    rows = []
    if result_path.exists():
        prior = pd.read_csv(result_path)
        rows = prior[prior.status == "ok"].to_dict("records")
    completed = {row["sample_id"] for row in rows}
    for item in pd.read_csv(MANIFEST).itertuples(index=False):
        if item.sample_id in completed:
            print(f"SKIP {item.sample_id}", flush=True); continue
        try:
            image_path = IMAGE_DIR / f"{item.sample_id}.webp"
            if not image_path.exists():
                image_path.write_bytes(requests.get(og_image(item.source_url), timeout=30).content)
            result = estimate([(image_path.read_bytes(), "image/webp")], 175, "flat", item.garment_type,
                              apply_statistical_correction=False)
            pred = {m["name"]: m["value_cm"] for m in result["measurements"]}
            scale = item.shoulder_in * 2.54 / pred["Shoulder width"]
            rows.append({"sample_id":item.sample_id,"source_url":item.source_url,"status":"ok",
                "predicted_chest_cm":pred["Chest circumference"]*scale,"actual_chest_cm":item.chest_pit_to_pit_in*2*2.54,
                "predicted_sleeve_cm":pred["Sleeve length"]*scale,"actual_sleeve_cm":item.sleeve_in*2.54,
                "predicted_length_cm":pred["Garment length"]*scale,"actual_length_cm":item.length_in*2.54,
                "quality_score":result["quality_score"],"vision_provider":result["vision_provider"],
                "segmentation_provider":result["segmentation_provider"],
                "segmentation_confidence":result["segmentation_confidence"]})
            print(f"OK {item.sample_id}", flush=True)
        except Exception as exc:
            rows.append({"sample_id":item.sample_id,"source_url":item.source_url,"status":f"failed: {exc}"})
            print(f"FAIL {item.sample_id}: {exc}", flush=True)
    output = pd.DataFrame(rows)
    output.to_csv(result_path, index=False)
    valid = output[output.status == "ok"]
    report = aggregate_errors(valid) if len(valid) else {"sample_count":0,"measurements":{}}
    report.update({"requested_samples":len(output),"failed_samples":int((output.status != "ok").sum()),
                   "calibration":"seller shoulder width","ground_truth":"seller-reported approximate measurements"})
    report_path = result_path.with_name(result_path.stem.replace("_results", "_report") + ".json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
