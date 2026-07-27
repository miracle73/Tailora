"""Build a pipeline-ready labelled dataset from public seller measurement seeds."""
from pathlib import Path
import re
import sys

import pandas as pd
import requests

ROOT = Path(__file__).parents[1]
SEED = ROOT / "validation_samples" / "public_seller_measurements_seed.csv"
SELLER_BENCHMARK = ROOT / "validation_samples" / "seller_benchmark.csv"
OUTPUT = ROOT / "validation_samples" / "tape_measured_garments.csv"
PENDING = ROOT / "validation_samples" / "public_seller_pending_images.csv"
IMAGE_DIR = ROOT / "validation_samples" / "images"


def og_image(url: str) -> str | None:
    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8).text
    match = re.search(r'<meta[^>]+(?:property|name)=["\']og:image["\'][^>]+content=["\']([^"\']+)', html, re.I)
    if not match:
        match = re.search(r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:property|name)=["\']og:image', html, re.I)
    return match.group(1).replace("&amp;", "&") if match else None


def main() -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    pending = []
    if SELLER_BENCHMARK.exists():
        for index, row in enumerate(pd.read_csv(SELLER_BENCHMARK).itertuples(index=False)):
            image_path = IMAGE_DIR / f"{row.sample_id}.webp"
            if not image_path.exists():
                continue
            rows.append({
                "sample_id": f"seller_{row.sample_id}",
                "source_url": row.source_url,
                "garment_type": row.garment_type,
                "photo_style": "flat",
                "wearer_height_cm": 175,
                "actual_chest_cm": row.chest_pit_to_pit_in * 5.08,
                "actual_waist_cm": "",
                "actual_shoulder_cm": row.shoulder_in * 2.54,
                "actual_sleeve_cm": row.sleeve_in * 2.54,
                "actual_length_cm": row.length_in * 2.54,
                "split": "holdout" if index % 5 == 0 else "train",
                "notes": "Existing seller benchmark row; seller-reported approximate flat measurements",
                "image_path": str(image_path.relative_to(ROOT)).replace("\\", "/"),
                "content_type": "image/webp",
                "marker_size_cm": "",
            })
    for row in pd.read_csv(SEED).itertuples(index=False):
        image_path = IMAGE_DIR / f"{row.sample_id}.webp"
        status = "missing_image"
        if not image_path.exists():
            try:
                image_url = og_image(row.source_url)
                if image_url:
                    image_path.write_bytes(requests.get(image_url, timeout=8).content)
                    status = "ok"
            except requests.RequestException:
                status = "download_failed"
        else:
            status = "ok"
        if image_path.exists():
            rows.append({**row._asdict(), "image_path": str(image_path.relative_to(ROOT)).replace("\\", "/"),
                         "content_type": "image/webp", "marker_size_cm": ""})
        else:
            pending.append({**row._asdict(), "missing_reason": status})
        print(f"{status}: {row.sample_id}", flush=True)
    if not rows:
        raise SystemExit("No public seller images could be downloaded")
    columns = ["sample_id", "image_path", "content_type", "source_url", "garment_type",
               "photo_style", "wearer_height_cm", "marker_size_cm", "actual_chest_cm",
               "actual_waist_cm", "actual_shoulder_cm", "actual_sleeve_cm",
               "actual_length_cm", "split", "notes"]
    pd.DataFrame(rows)[columns].to_csv(OUTPUT, index=False)
    if pending:
        pd.DataFrame(pending).to_csv(PENDING, index=False)
    elif PENDING.exists():
        PENDING.unlink()
    print(f"wrote {len(rows)} rows to {OUTPUT}")
    print(f"pending image rows: {len(pending)}")


if __name__ == "__main__":
    sys.exit(main())
