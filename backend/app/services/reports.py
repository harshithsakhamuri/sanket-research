"""Per-project PDF report (reportlab)."""
from __future__ import annotations

from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from bhoomiguard import config as C
from bhoomiguard.bundle import DISCLAIMER

from ..db import Prediction

HEAD = colors.HexColor("#1c5cab")
GRID = colors.HexColor("#c9c8c2")


def _table(rows: list[list], widths: list[float] | None = None) -> Table:
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef4fc")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0d366b")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t


def build_pdf(p: Prediction, model_meta: dict) -> bytes:
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm,
                            bottomMargin=14 * mm, title=f"SANKET report {p.project_id or p.id}")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], textColor=HEAD, fontSize=16)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=HEAD, fontSize=11.5, spaceBefore=8)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=12)
    small = ParagraphStyle("s", parent=body, fontSize=7.5, textColor=colors.HexColor("#52514e"))
    el = [Paragraph("SANKET - project delay-risk report", h1),
          Paragraph(f"Project <b>{p.project_id or '(no id)'}</b> &middot; {p.district} &middot; stage {p.current_stage} "
                    f"&middot; assessed {p.created_at:%Y-%m-%d %H:%M} UTC by {p.username}", body), Spacer(1, 6)]
    el += [Paragraph("Model-estimated risk", h2), _table([
        ["Delay probability", "Risk tier", "Flagged", "Threshold (cost ratio)", "Conformal (90%)"],
        [f"{p.probability:.1%}", p.risk_tier, "Yes" if p.flagged else "No",
         f"{p.threshold:.3f} (ratio {p.cost_ratio:g})", p.conformal_label],
    ])]
    if p.warnings:
        el.append(Paragraph("Warnings: " + " ".join(p.warnings), small))
    el.append(Paragraph("Project inputs", h2))
    rows = [["Field", "Value", "Field", "Value"]]
    items = [(C.LABELS[f], p.inputs[f]) for f in C.FEATURES]
    for i in range(0, len(items), 2):
        a = items[i]
        b = items[i + 1] if i + 1 < len(items) else ("", "")
        rows.append([a[0], str(a[1]), b[0], str(b[1])])
    el.append(_table(rows, [45 * mm, 40 * mm, 45 * mm, 40 * mm]))
    if p.top_factors:
        el.append(Paragraph("Top factors (SHAP, log-odds contribution)", h2))
        el.append(_table([["Factor", "Value", "Contribution", "Effect"]] +
                         [[f["label"], str(f["value"]), f"{f['shap']:+.3f}", f["direction"]] for f in p.top_factors]))
    rec = p.recourse
    if rec:
        el.append(Paragraph("Recommended actions (model-estimated)", h2))
        if rec["status"] == "not_flagged":
            el.append(Paragraph("The project is below the decision threshold; no action set is required.", body))
        else:
            if rec["actions"]:
                el.append(_table([["Action", "Current", "Proposed", "Change", "Effort"]] +
                                 [[a["label"], f"{a['current']:g}", f"{a['proposed']:g}", f"{a['change']:+g}",
                                   f"{a['effort']:.2f}"] for a in rec["actions"]]))
            verdict = ("brings the model-estimated risk below the threshold" if rec["valid"]
                       else "does NOT bring the model-estimated risk below the threshold (no feasible plan; best effort shown)")
            el.append(Paragraph(f"This plan {verdict}: risk {rec['original_risk']:.1%} &rarr; {rec['new_risk']:.1%}; "
                                f"total effort {rec['effort']:.2f} (MAD-scaled); safety margin {rec.get('margin', 0):g}.", body))
    if p.stability and p.stability.get("badge"):
        s = p.stability
        el.append(Paragraph(f"Advice stability: <b>{s['badge']}</b> - the plan stays below the threshold under "
                            f"{s['n_valid']}/{s['n_models']} bootstrap retrains of the model.", body))
    ra = p.rule_advice
    if ra:
        el.append(Paragraph("Comparison with the previous rule-based advice", h2))
        fired = ", ".join(r["advice"] for r in ra["fired_rules"]) or "no rule fired"
        el.append(Paragraph(f"Rules fired: {fired}.", body))
        el.append(_table([["Rule plan", "Model-estimated new risk", "Clears threshold", "Effort"]] + [
            [n.replace("_", " "), f"{ra[n]['new_risk']:.1%}", "Yes" if ra[n]["clears_threshold"] else "No",
             f"{ra[n]['effort']:.2f}"] for n in ("rule_minimum", "rule_full")]))
    el.append(Paragraph("Model and data", h2))
    el.append(_table([["Model version", "Model", "Calibration", "Dataset SHA-256"],
                      [f"v{p.model_version}", model_meta.get("model_label", ""), model_meta.get("calibration_method", ""),
                       Paragraph(model_meta.get("data_sha256", ""), small)]], [25 * mm, 40 * mm, 25 * mm, 80 * mm]))
    el += [Spacer(1, 8), Paragraph(DISCLAIMER, small)]
    doc.build(el)
    return buf.getvalue()
