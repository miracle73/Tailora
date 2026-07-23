# Core AI Pattern Engine — MVP

Tailora's current MVP estimates garment measurements from photos or short
videos. It performs upload validation, video frame sampling, image-quality
checks, zero-shot foreground segmentation, pixel-derived measurements,
baseline garment/fit detection, confidence reporting, manual correction and
CSV export. The original parametric shirt-pattern API remains available.

## Run

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest
.venv\Scripts\uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000`. API documentation is at `/docs`.

## Validation and deployment

Garment silhouettes use the `mattmdjaga/segformer_b2_clothes` SegFormer model.
It loads on first use and is cached in memory. Set
`GARMENT_SEGMENTATION_MODEL` to select a compatible replacement. Invalid masks
fall back to OpenCV GrabCut; API results identify the segmentation provider.

Run a labelled benchmark manifest with `app.benchmark.run_manifest`, then pass
its output to `app.validation_pipeline.validate_and_train` for raw and holdout
MAE/RMSE/bias plus reusable Huber calibration models. `Dockerfile` and
`render.yaml` package a private beta; set `OPENROUTER_API_KEY` and
`BETA_PASSWORD` in the hosting environment. The beta username is `tailora`.

## MVP boundaries

- Vision currently uses a classical OpenCV baseline, not a trained fashion model.
- Perspective, folds and occlusion can produce large measurement errors.
- Production launch requires labelled tape-measure data and MAE/RMSE validation.
- Geometry is an early parametric block, not production-ready tailoring logic.
- Seam allowances, notches, grainlines, curves, DXF/AAMA export, fabric physics,
  trained regression, scan uncertainty, and sample-fit calibration come next.
- Never cut production fabric without validating the output on a toile/sample.
