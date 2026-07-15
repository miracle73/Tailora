# Core AI Pattern Engine — MVP

Working vertical slice for a men's dress-shirt pattern. It validates body
measurements, applies explicit fit/ease rules, drafts five pattern pieces, and
returns metadata plus a printable SVG preview. The AI agent is intentionally an
intake/orchestration layer; deterministic geometry remains auditable.

## Run

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest
.venv\Scripts\uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs`, then call `POST /patterns`.

## MVP boundaries

- Input is validated measurements, not raw scan processing yet.
- Geometry is an early parametric block, not production-ready tailoring logic.
- Seam allowances, notches, grainlines, curves, DXF/AAMA export, fabric physics,
  trained regression, scan uncertainty, and sample-fit calibration come next.
- Never cut production fabric without validating the output on a toile/sample.
