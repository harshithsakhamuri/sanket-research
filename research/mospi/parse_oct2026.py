"""Parse the PAIMANA Flash Report (October 2026, 492nd issue) with pdfplumber.

Layout (PDF pages; printed page N = PDF page N + 1):
  Table 1  Ministry-wise ongoing projects     PDF 24-25
  Table 2  State-wise ongoing projects        PDF 27-35
  Table 5  Ongoing projects, North-East       PDF 43-54
  Table 6  All ongoing projects               PDF 56-157

Tables 5 and 6 share one layout. Each project is a block in the text column:
name lines, ``(Agency)`` lines, ``(Project Code)``, then ``(Legacy OCMS) (PMGID)``,
which closes the block. Ministry ("Allocated To") and sector are printed as header
lines between blocks, and every sector ends with a ``Total (n)`` row. Numeric
columns are assigned to the block whose vertical span contains them. Inside a
column the bracket style gives the value: ``x`` = original / approval date,
``(x)`` = revised / start date; ``(-)`` and ``NA`` are blank in the PDF.

Nothing is filtered here: every printed project is returned, anomalies are logged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pdfplumber

from .parse import norm, parse_number, strip_brackets

PRINTED_OFFSET = 1
TABLE1_PDF_PAGES = (24, 25)
TABLE2_PDF_PAGES = tuple(range(27, 36))
TABLE5_PDF_PAGES = tuple(range(43, 55))
TABLE6_PDF_PAGES = tuple(range(56, 158))
REPORT_MONTH = "2026-10"
PAGE_STRIDE = 10_000.0          # global y = page index * stride + top
FOOTER_TOP = 1440.0

# Tables 5/6 columns (points); text columns by left edge, numeric columns by centre.
SL_MAX, TEXT_MAX, STATE_MAX = 84.0, 470.0, 565.0
TEXT_MAX_T5 = 454.0             # Table 5's state column starts further left (x0 ~457)
NUM_BOUNDS = [("approval", 650.0), ("doc", 750.0), ("cost", 840.0), ("expenditure", 930.0), ("progress", 1e9)]

NA = {"NA", "N.A.", "-", ""}
CODE_RE = re.compile(r"^\((\d{6})\)$")
LEGACY_RE = re.compile(r"^\(([^()]*)\)\s*\(([^()]*)\)$")
TOTAL_RE = re.compile(r"^Total \((\d+)\)$")


def parse_mmyyyy(s: str | None) -> str | None:
    """'03/2023' -> '2023-03'; '-', 'NA' -> None."""
    if s is None:
        return None
    s = s.strip()
    if s in NA:
        return None
    m = re.fullmatch(r"(\d{2})/(\d{4})", s)
    if not m or not 1 <= int(m.group(1)) <= 12:
        raise ValueError(f"unrecognised date '{s}'")
    return f"{m.group(2)}-{m.group(1)}"


def _num(s: str | None) -> float | None:
    if s is None:
        return None
    s = s.strip()
    return None if s in NA else parse_number(s)


# ---------------------------------------------------------------- word helpers
def _body_words(pdf, pno: int) -> list[dict]:
    page = pdf.pages[pno - 1]
    words = page.extract_words()
    hdr = [w["top"] for w in words if w["text"] in ("(PMGID)", "Crore")]
    cut = (max(hdr) + 4.0) if hdr else 200.0
    notes = [w["top"] for w in words if w["text"] == "Note:" and float(w["x0"]) < SL_MAX]
    bottom = min(notes) - 2.0 if notes else FOOTER_TOP   # report footnotes after the last Total row
    out = []
    for w in words:
        if cut < w["top"] < bottom:
            w = dict(w)
            w["g"] = (pno - 1) * PAGE_STRIDE + float(w["top"])
            w["page"] = pno
            out.append(w)
    return out


def _lines(words: list[dict], tol: float = 2.5) -> list[dict]:
    """Group words into lines: {'g', 'page', 'top', 'x0', 'text', 'words'}."""
    out: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (w["g"], w["x0"])):
        if out and abs(out[-1][0]["g"] - w["g"]) < tol:
            out[-1].append(w)
        else:
            out.append([w])
    res = []
    for grp in out:
        grp.sort(key=lambda w: w["x0"])
        res.append({"g": grp[0]["g"], "page": grp[0]["page"], "top": float(grp[0]["top"]),
                    "x0": float(grp[0]["x0"]), "text": " ".join(w["text"] for w in grp), "words": grp})
    return res


def _col(w: dict, text_max: float = TEXT_MAX) -> str:
    x0 = float(w["x0"])
    if x0 < SL_MAX:
        return "sl"
    if x0 < text_max:
        return "text"
    if x0 < STATE_MAX:
        return "state"
    c = (float(w["x0"]) + float(w["x1"])) / 2
    for col, hi in NUM_BOUNDS:
        if c < hi:
            return col
    raise AssertionError


# ---------------------------------------------------------------- Tables 5 / 6
@dataclass
class Seg:
    kind: str                      # 'project' | 'total'
    g0: float
    g1: float
    page: int
    ministry: str | None = None
    sector: str | None = None
    text: list[str] = field(default_factory=list)
    words: dict[str, list[dict]] = field(default_factory=dict)
    total_n: int | None = None


def parse_project_table(pdf, pages: tuple[int, ...], ministries: list[str], sectors: list[str],
                        has_legacy: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Returns (projects, per-sector Total rows, issues). Table 6 blocks end with the
    ``(Legacy) (PMGID)`` line; Table 5 blocks end with the ``(Project Code)`` line."""
    end_re = LEGACY_RE if has_legacy else CODE_RE
    text_max = TEXT_MAX if has_legacy else TEXT_MAX_T5
    col = lambda w: _col(w, text_max)  # noqa: E731
    known_m = {norm(m): m for m in ministries}
    known_s = {norm(s): s for s in sectors}
    words = [w for p in pages for w in _body_words(pdf, p)]
    text_lines = _lines([w for w in words if col(w) == "text"])
    other = [w for w in words if col(w) != "text"]
    issues: list[dict] = []

    segs: list[Seg] = []
    ministry = sector = None
    cur: list[dict] = []
    for ln in text_lines:
        t = ln["text"].strip()
        if not cur and norm(t) in known_m:
            ministry, sector = known_m[norm(t)], None
            continue
        if not cur and norm(t) in known_s:
            sector = known_s[norm(t)]
            continue
        m = TOTAL_RE.match(t)
        if m and not cur:
            segs.append(Seg("total", ln["g"], ln["g"], ln["page"], ministry, sector, [t], total_n=int(m.group(1))))
            continue
        cur.append(ln)
        if end_re.match(t):
            segs.append(Seg("project", cur[0]["g"], ln["g"], cur[0]["page"], ministry, sector,
                            [x["text"] for x in cur]))
            cur = []
    if cur:
        issues.append({"serial_no": None, "field": "layout", "issue": f"unterminated block: {[x['text'] for x in cur]}"})

    # State names (long "Multi-States (...)" lists) can run past the end of their block,
    # so state words go to the last project block that starts at or above them.
    projects = [s for s in segs if s.kind == "project"]
    for w in [w for w in other if col(w) == "state"]:
        owner = None
        for s in projects:
            if s.g0 - 6 <= w["g"]:
                owner = s
        if owner is None:
            issues.append({"serial_no": None, "field": "layout", "issue": f"stray state word p{w['page']}: {w['text']}"})
            continue
        owner.words.setdefault("state", []).append(w)
    # numeric and serial words go to the segment whose vertical span contains them
    for w in [w for w in other if col(w) != "state"]:
        best, bd = None, None
        for s in segs:
            lo, hi = (s.g0 - 14, s.g1 + 14) if s.kind == "total" else (s.g0 - 8, s.g1 + 8)
            d = 0.0 if lo <= w["g"] <= hi else min(abs(w["g"] - lo), abs(w["g"] - hi))
            if d == 0.0:
                d = -1.0 / (1.0 + abs(w["g"] - (s.g0 + s.g1) / 2))   # inside: prefer nearer centre
            if bd is None or d < bd:
                best, bd = s, d
        if best is None or bd > 20:
            issues.append({"serial_no": None, "field": "layout", "issue": f"stray word p{w['page']}: {w['text']}"})
            continue
        best.words.setdefault(col(w), []).append(w)

    def toks(s: Seg, col: str) -> list[str]:
        return [w["text"] for w in sorted(s.words.get(col, []), key=lambda w: (w["g"], w["x0"]))]

    rows, totals = [], []
    for s in segs:
        if s.kind == "total":
            c = [strip_brackets(x) for x in toks(s, "cost")]
            totals.append({"ministry": s.ministry, "sector": s.sector, "projects": s.total_n, "pdf_page": s.page,
                           "original_cost": next((_num(v) for k, v in c if k == "plain"), None),
                           "revised_cost": next((_num(v) for k, v in c if k == "round"), None),
                           "cumulative_expenditure": _num(toks(s, "expenditure")[0]) if toks(s, "expenditure") else None})
            continue
        sl = toks(s, "sl")
        serial = int(sl[0]) if len(sl) == 1 and sl[0].isdigit() else None
        if serial is None:
            issues.append({"serial_no": None, "field": "serial", "issue": f"sl tokens {sl} near '{s.text[0][:60]}'"})
        lines = s.text if has_legacy else s.text + ["(-) (-)"]
        legacy = LEGACY_RE.match(lines[-1])
        code = agency = None
        name_lines = lines[:-1]
        if len(lines) >= 3 and CODE_RE.match(lines[-2]):
            code = CODE_RE.match(lines[-2]).group(1)
            body = lines[:-2]
            k = len(body) - 1
            while k >= 0 and not body[k].startswith("("):
                k -= 1
            if k >= 1:
                agency_txt = " ".join(body[k:])
                if agency_txt.endswith(")"):
                    agency = agency_txt[1:-1].strip()
                    name_lines = body[:k]
                else:
                    issues.append({"serial_no": serial, "field": "agency", "issue": f"unclosed agency '{agency_txt}'"})
                    name_lines = body
            else:
                issues.append({"serial_no": serial, "field": "agency", "issue": f"no agency line in {body}"})
                name_lines = body
        else:
            issues.append({"serial_no": serial, "field": "project_code", "issue": f"lines: {lines[-3:]}"})

        def pick(col: str) -> dict[str, str | None]:
            out: dict[str, str | None] = {"plain": None, "round": None}
            for t in toks(s, col):
                kind, inner = strip_brackets(t)
                if kind not in out or out[kind] is not None:
                    issues.append({"serial_no": serial, "field": col, "issue": f"unexpected token '{t}'"})
                    continue
                out[kind] = inner
            return out

        def safe(fn, v, what):
            try:
                return fn(v)
            except ValueError as e:
                issues.append({"serial_no": serial, "field": what, "issue": str(e)})
                return None
        appr, doc, cost = pick("approval"), pick("doc"), pick("cost")
        exp, prog = toks(s, "expenditure"), toks(s, "progress")
        for what, tk in (("expenditure", exp), ("progress", prog)):
            if len(tk) != 1:
                issues.append({"serial_no": serial, "field": what, "issue": f"expected 1 token, got {tk}"})
        state = re.sub(r"\s+", " ", " ".join(toks(s, "state"))).strip()
        rows.append({
            "serial_no": serial, "pdf_page": s.page, "printed_page": s.page - PRINTED_OFFSET,
            "ministry": s.ministry, "sector": s.sector,
            "project_name": " ".join(name_lines).strip(), "agency": agency, "project_code": code,
            "legacy_ocms_code": (None if not legacy or legacy.group(1).strip() in NA else legacy.group(1).strip()),
            "pmgid": (None if not legacy or legacy.group(2).strip() in NA else legacy.group(2).strip()),
            "state": state or None,
            "date_of_approval": safe(parse_mmyyyy, appr["plain"], "date_of_approval"),
            "start_date": safe(parse_mmyyyy, appr["round"], "start_date"),
            "original_completion": safe(parse_mmyyyy, doc["plain"], "original_completion"),
            "revised_completion": safe(parse_mmyyyy, doc["round"], "revised_completion"),
            "original_cost_cr": safe(_num, cost["plain"], "original_cost_cr"),
            "revised_cost_cr": safe(_num, cost["round"], "revised_cost_cr"),
            "cumulative_expenditure_cr": safe(_num, exp[0] if exp else None, "cumulative_expenditure_cr"),
            "physical_progress_pct": safe(_num, prog[0] if prog else None, "physical_progress_pct"),
        })
    return pd.DataFrame(rows), pd.DataFrame(totals), issues


# ---------------------------------------------------------------- Tables 1 / 2
def _summary_rows(pdf, pages, label_cols: dict[str, tuple[float, float]], sector_col: tuple[float, float],
                  count_col: tuple[float, float], cost_col: tuple[float, float], exp_col: tuple[float, float]):
    """Generic parser for the ministry-/state-wise summary tables. Each data row is
    anchored on its integer count; original cost sits just above it, (revised) just
    below, expenditure on the same line. Label columns are returned as words with
    their global y so callers can group them."""
    words = [w for p in pages for w in _body_words(pdf, p)]

    def inside(w, rng):
        c = (float(w["x0"]) + float(w["x1"])) / 2
        return rng[0] <= c < rng[1]
    anchors = sorted([w for w in words if inside(w, count_col) and w["text"].isdigit()], key=lambda w: w["g"])
    rows = []
    for a in anchors:
        g = a["g"]
        near = lambda rng, lo, hi: sorted([w for w in words if inside(w, rng) and lo <= w["g"] - g <= hi],  # noqa: E731
                                          key=lambda w: (w["g"], w["x0"]))
        cost = near(cost_col, -14, 14)
        plain = [w for w in cost if not w["text"].startswith("(") and w["g"] < g + 1]
        rnd = [w for w in cost if w["text"].startswith("(") and w["g"] > g - 1]
        exp = near(exp_col, -3, 3)
        sec = " ".join(w["text"] for w in near(sector_col, -9, 9))
        rows.append({"g": g, "page": a["page"], "projects": int(a["text"]), "sector": sec,
                     "original_cost": parse_number(plain[-1]["text"]) if plain else None,
                     "revised_cost": parse_number(rnd[0]["text"].strip("()")) if rnd else None,
                     "cumulative_expenditure": parse_number(exp[0]["text"]) if exp else None})
    labels = {k: sorted([w for w in words if inside(w, rng)], key=lambda w: (w["g"], w["x0"]))
              for k, rng in label_cols.items()}
    return pd.DataFrame(rows), labels


def _group_label(rows: pd.DataFrame, words: list[dict], drop_g: list[float] | None = None) -> list[str]:
    """Label each row with the text printed in a label column between the previous
    'Total' row and the row's own group Total (labels are centred on their group).
    Words within 4 pt of a ``drop_g`` position (the "PAN India" sub-rows) are ignored;
    a name repeated after a page break ("Bihar Bihar") is collapsed."""
    drop_g = drop_g or []
    words = [w for w in words if not any(abs(w["g"] - d) < 4 for d in drop_g)]
    totals = rows.index[rows.sector.str.strip() == "Total"].tolist()
    out = [""] * len(rows)
    start_g = -1e18
    prev = 0
    for ti in totals:
        end_g = rows.loc[ti, "g"] + 3
        toks = [w["text"] for w in words if start_g < w["g"] <= end_g and not w["text"].isdigit()]
        h = len(toks) // 2
        if toks and len(toks) % 2 == 0 and toks[:h] == toks[h:]:
            toks = toks[:h]
        for i in range(prev, ti + 1):
            out[i] = " ".join(toks)
        start_g, prev = end_g, ti + 1
    return out


def parse_table1(pdf) -> pd.DataFrame:
    rows, labels = _summary_rows(pdf, TABLE1_PDF_PAGES, {"ministry": (88.0, 420.0)}, (420.0, 600.0),
                                 (640.0, 720.0), (750.0, 870.0), (900.0, 1010.0))
    rows["ministry"] = _group_label(rows, labels["ministry"])
    # the grand total is the last row and has no sector text; mark it so it is not a ministry cell
    last = rows.index[-1]
    if rows.loc[last, "sector"].strip() == "" and rows.loc[last, "projects"] == rows.loc[
            rows.sector == "Total", "projects"].sum():
        rows.loc[last, ["ministry", "sector"]] = ["ALL", "Total"]
    return rows.drop(columns="g")


def parse_table2(pdf) -> pd.DataFrame:
    """State-wise table. Each state group also lists, on rows labelled "PAN India",
    the PAN-India telecom projects allocated to it (``pan_india`` = True)."""
    rows, labels = _summary_rows(pdf, TABLE2_PDF_PAGES, {"state": (100.0, 245.0)},
                                 (460.0, 620.0), (640.0, 720.0), (770.0, 880.0), (920.0, 1010.0))
    pan = [w["g"] for w in labels["state"] if w["text"] == "PAN"]
    rows["pan_india"] = [any(abs(g - p) < 4 for p in pan) for g in rows.g]
    rows["state"] = _group_label(rows, labels["state"], drop_g=pan)
    return rows.drop(columns="g")


# ---------------------------------------------------------------- entry point
def parse_pdf(path: Path | str) -> dict:
    with pdfplumber.open(str(path)) as pdf:
        t1 = parse_table1(pdf)
        t2 = parse_table2(pdf)
        ministries = sorted({m for m in t1.ministry if m and m != "ALL"})
        sectors = sorted({s for s in t1.sector if s and s != "Total"})
        t6, t6_totals, issues = parse_project_table(pdf, TABLE6_PDF_PAGES, ministries, sectors)
        t5, t5_totals, issues5 = parse_project_table(pdf, TABLE5_PDF_PAGES, ministries, sectors, has_legacy=False)
        n_pages = len(pdf.pages)
    return {"table1": t1, "table2": t2, "table6": t6, "table6_totals": t6_totals, "table5": t5,
            "table5_totals": t5_totals, "issues": issues, "issues_table5": issues5, "n_pages": n_pages}
