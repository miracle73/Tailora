# Online validation sample — 2026-07-21

Source: Vinted listing for an Artefact men's slim-fit plaid shirt.

Published seller measurements (converted from inches):

- Chest circumference: 121.9 cm (24 in pit-to-pit × 2)
- Sleeve length: 66.7 cm (26.25 in)
- Garment length: 82.6 cm (32.5 in)

Method: The published garment length was used as the single scale calibration;
chest and sleeve were held out for comparison. The listing image is hanging,
not laid flat, so folds and perspective are present.

| Output | Tailora | Seller value | Absolute error |
|---|---:|---:|---:|
| Chest circumference | 143.5 cm | 121.9 cm | 21.6 cm |
| Sleeve length | 62.2 cm | 66.7 cm | 4.5 cm |
| Garment length (calibration) | 82.5 cm | 82.6 cm | 0.1 cm |

OpenRouter identified the garment as a shirt and the fit as regular; the seller
described it as slim fit. This one-sample test fails the accuracy bar for chest
and fit, and is not sufficient for aggregate model validation.

## Sample 2 — Tommy Hilfiger shirt

Source: Vinted listing with seller measurements. Published garment length was
again used only for scale calibration.

| Output | Tailora | Seller value | Absolute error |
|---|---:|---:|---:|
| Chest circumference | 101.7 cm | 99.1 cm | 2.6 cm |
| Sleeve length | 45.8 cm | 57.2 cm | 11.4 cm |
| Garment length (calibration) | 62.2 cm | 62.2 cm | 0.0 cm |

OpenRouter identified the garment as a shirt with regular fit. Chest was close,
but sleeve geometry failed the accuracy target.
