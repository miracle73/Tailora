from hashlib import sha256
from html import escape
from .models import Fit, PatternRequest, PatternResponse, Piece

EASE = {
    Fit.slim: {"chest": 8.0, "waist": 7.0, "bicep": 5.0},
    Fit.regular: {"chest": 12.0, "waist": 11.0, "bicep": 7.0},
    Fit.relaxed: {"chest": 18.0, "waist": 17.0, "bicep": 10.0},
}


def _piece(name: str, points: list[tuple[float, float]], qty: int = 2) -> Piece:
    return Piece(name=name, points_cm=[(round(x, 2), round(y, 2)) for x, y in points], cut_quantity=qty)


def draft(req: PatternRequest) -> PatternResponse:
    if req.template_id not in {"classic_dress_shirt", "slim_dress_shirt"}:
        raise ValueError("unsupported template_id")
    m, e = req.measurements, EASE[req.fit]
    quarter_chest = (m.chest + e["chest"]) / 4
    quarter_waist = (m.waist + e["waist"]) / 4
    armhole = m.chest / 6 + 7
    shoulder = m.shoulder_width / 2
    body_len = m.back_length
    sleeve_w = (m.bicep + e["bicep"]) / 2
    cuff_w = (m.neck * 0.48 + 5) / 2

    pieces = [
        _piece("front", [(0, 0), (shoulder, 0), (quarter_chest, armhole),
                          (quarter_waist, body_len), (0, body_len)]),
        _piece("back", [(0, 0), (shoulder, 0), (quarter_chest, armhole),
                         (quarter_waist, body_len), (0, body_len)], 1),
        _piece("sleeve", [(0, 0), (sleeve_w / 2, armhole * .55),
                           (cuff_w, m.arm_length), (-cuff_w, m.arm_length),
                           (-sleeve_w / 2, armhole * .55)]),
        _piece("collar", [(0, 0), (m.neck / 2 + 1.5, 0),
                           (m.neck / 2 + 1.5, 8), (0, 8)], 2),
        _piece("cuff", [(0, 0), (m.neck * .48 + 5, 0),
                         (m.neck * .48 + 5, 12), (0, 12)], 2),
    ]
    pattern_id = sha256(req.model_dump_json().encode()).hexdigest()[:16]
    metadata = {
        "units": "cm", "template_id": req.template_id, "fit": req.fit.value,
        "measurements": m.model_dump(), "ease": e,
        "status": "MVP draft; sample fitting required before production",
    }
    return PatternResponse(pattern_id=pattern_id, pieces=pieces,
                           metadata=metadata, svg=_svg(pieces, pattern_id))


def _svg(pieces: list[Piece], pattern_id: str) -> str:
    scale, margin, xoff = 10, 20, 20
    shapes = []
    max_h = 0.0
    for piece in pieces:
        xs = [p[0] for p in piece.points_cm]
        ys = [p[1] for p in piece.points_cm]
        min_x, max_x, max_y = min(xs), max(xs), max(ys)
        pts = " ".join(f"{xoff + (x-min_x)*scale:.1f},{margin+y*scale:.1f}" for x, y in piece.points_cm)
        shapes.append(f'<polygon points="{pts}" fill="none" stroke="black"/>')
        shapes.append(f'<text x="{xoff}" y="15" font-size="12">{escape(piece.name)}</text>')
        xoff += (max_x - min_x) * scale + 50
        max_h = max(max_h, max_y * scale)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{xoff}" '
            f'height="{max_h + 40}" data-pattern-id="{pattern_id}">' + "".join(shapes) + "</svg>")

