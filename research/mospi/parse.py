"""Parse the project tables of the MoSPI Flash Report (June 2024) with pdfplumber.

Table 7 ("Project List: Ongoing Projects as of 30th June 2024", printed pages 33-302,
PDF pages 35-304) is parsed word-by-word using x-coordinates of its fixed column
layout. Each project block starts at its serial number in the "Sl No" column and
runs to the next serial number, across page breaks. Inside a block the bracket
style identifies the value: ``x`` original, ``(x)`` revised, ``{x}`` anticipated.
State and sector labels are printed only on the first row of a group, so they are
carried forward, and their (wrapped) text is matched to the names printed in
Tables 1 and 2 of the same PDF.

Table 6 (North-East region, printed pages 12-32, PDF pages 14-34) is parsed only
for its project codes, to check overlap with Table 7 and to set ``is_north_east``.

Printed page N of the report is PDF page N + 2.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pdfplumber

PRINTED_OFFSET = 2  # PDF page = printed page + 2
TABLE7_PDF_PAGES = range(35, 305)   # printed 33-302
TABLE6_PDF_PAGES = range(14, 35)    # printed 12-32
TABLE1_PDF_PAGES = (3, 4)           # printed 1-2
TABLE2_PDF_PAGES = (5, 6)           # printed 3-4
FOOTER_TOP = 740.0                  # page footer "N of 302" sits at top ~747
TITLE_TOP = 90.0                    # running header + table title sit above this

# Table 7 column layout (points). Text columns are assigned by the word's left edge,
# numeric columns by the word's centre.
T7_STATE_MAX = 82.0
T7_SECTOR_MAX = 145.0
T7_SL_MAX = 172.0
T7_NAME_MAX = 272.0
T7_NUM_BOUNDS = [("approval", 326.0), ("commissioning", 398.0), ("cost", 471.0),
                 ("expenditure", 530.0), ("progress", 1e9)]
# Table 6 layout: serial number is printed glued to the first word of the name.
T6_NAME_MIN, T6_NAME_MAX = 186.0, 310.0

NA = {"N.A.", "NA", "-", ""}
CODE_RE = re.compile(r"^\(([A-Z]?\d{6,10})\)$")
MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}


# ---------------------------------------------------------------- value parsers
def strip_brackets(tok: str) -> tuple[str, str]:
    """('plain'|'round'|'curly', inner text) for ``x``, ``(x)`` and ``{x}``."""
    t = tok.strip()
    if t.startswith("(") and t.endswith(")"):
        return "round", t[1:-1].strip()
    if t.startswith("{") and t.endswith("}"):
        return "curly", t[1:-1].strip()
    return "plain", t


def parse_number(s: str) -> float | None:
    """'1,718.59' -> 1718.59; 'N.A.' -> None. Commas are dropped (the report mixes
    Indian and Western digit grouping)."""
    s = s.strip()
    if s in NA:
        return None
    return float(s.replace(",", ""))


def parse_month_year(s: str) -> str | None:
    """'10/2013' -> '2013-10'; 'May-23' -> '2023-05'; 'N.A.' -> None."""
    s = s.strip()
    if s in NA:
        return None
    m = re.fullmatch(r"(\d{1,2})/(\d{4})", s)
    if m:
        mo, yr = int(m.group(1)), int(m.group(2))
    else:
        m = re.fullmatch(r"([A-Z][a-z]{2})-(\d{2})", s)
        if not m or m.group(1) not in MONTHS:
            raise ValueError(f"unrecognised date '{s}'")
        mo, yr = MONTHS[m.group(1)], 2000 + int(m.group(2))
    if not 1 <= mo <= 12:
        raise ValueError(f"month out of range in '{s}'")
    return f"{yr:04d}-{mo:02d}"


def months_between(a: str | None, b: str | None) -> float | None:
    """Whole months from YYYY-MM ``a`` to YYYY-MM ``b`` (b - a)."""
    if a is None or b is None or pd.isna(a) or pd.isna(b):
        return None
    ya, ma = map(int, a.split("-"))
    yb, mb = map(int, b.split("-"))
    return float((yb - ya) * 12 + (mb - ma))


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().upper()


# ---------------------------------------------------------------- summary tables
def parse_overview(pdf: pdfplumber.PDF, pages: tuple[int, ...]) -> pd.DataFrame:
    """Tables 1/2: name, projects, original cost, revised-or-original cost,
    anticipated cost and cumulative expenditure (Rs crore), plus the Total row."""
    lines: list[str] = []
    for p in pages:
        lines += (pdf.pages[p - 1].extract_text() or "").splitlines()
    row_re = re.compile(r"^(?:(\d+) )?(.+?) (\d+) ([\d,]+\.\d+) ([\d,]+\.\d+)$")
    rows = []
    for i, ln in enumerate(lines):
        m = row_re.match(ln.strip())
        if not m:
            continue
        name = m.group(2).strip()
        if m.group(1) is None and name != "Total":
            continue
        rev = re.fullmatch(r"\(([\d,\.]+)\)", lines[i + 1].strip())
        ant = re.fullmatch(r"\{([\d,\.]+)\}", lines[i + 2].strip())
        rows.append({"name": name, "projects": int(m.group(3)), "original_cost": parse_number(m.group(4)),
                     "cumulative_expenditure": parse_number(m.group(5)),
                     "revised_or_original_cost": parse_number(rev.group(1)) if rev else None,
                     "anticipated_cost": parse_number(ant.group(1)) if ant else None})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Table 7
@dataclass
class Block:
    serial: int
    pdf_page: int
    top: float
    cols: dict[str, list[tuple[int, float, float, str]]] = field(default_factory=dict)  # (page, top, x0, text)

    def add(self, col: str, page: int, w: dict) -> None:
        self.cols.setdefault(col, []).append((page, float(w["top"]), float(w["x0"]), w["text"]))


def _body_words(page) -> list[dict]:
    words = page.extract_words()
    hdr = [w["top"] for w in words if w["text"] == "(MM/YYYY)"]
    cut = (max(hdr) + 2.0) if hdr else TITLE_TOP
    return [w for w in words if cut < w["top"] < FOOTER_TOP]


def _t7_column(w: dict) -> str:
    x0 = float(w["x0"])
    if x0 < T7_STATE_MAX:
        return "state"
    if x0 < T7_SECTOR_MAX:
        return "sector"
    if x0 < T7_SL_MAX:
        return "sl"
    if x0 < T7_NAME_MAX:
        return "name"
    c = (float(w["x0"]) + float(w["x1"])) / 2
    for col, hi in T7_NUM_BOUNDS:
        if c < hi:
            return col
    raise AssertionError


def _lines(items: list[tuple[int, float, float, str]], tol: float = 3.0) -> list[str]:
    """Group (page, top, x0, text) into text lines in reading order."""
    items = sorted(items, key=lambda t: (t[0], t[1], t[2]))
    out: list[list[tuple]] = []
    for it in items:
        if out and out[-1][0][0] == it[0] and abs(out[-1][0][1] - it[1]) < tol:
            out[-1].append(it)
        else:
            out.append([it])
    return [" ".join(t[3] for t in sorted(g, key=lambda t: t[2])) for g in out]


def _segment_labels(stream: list[tuple[int, int, str]], known: list[str], kind: str) -> dict[int, str]:
    """Assign a label to each block from a column's word stream.

    ``stream`` holds (block index, starts_on_anchor_line, word). A new label starts at a
    word on a block's first line once the running text is already a complete known name.
    Returns {block index where a label starts: label}.
    """
    # Long names wrap mid-word ("CHHATTISGA" / "RH"), so compare with spaces removed.
    canon = {norm(k).replace(" ", ""): norm(k) for k in known}

    def key(ws: list[str]) -> str:
        return norm("".join(ws)).replace(" ", "")
    raw: dict[int, str] = {}
    cur_block, cur_words = None, []
    for b, on_anchor, word in stream:
        if cur_block is None or (on_anchor and b != cur_block and key(cur_words) in canon):
            if cur_block is not None:
                raw[cur_block] = key(cur_words)
            cur_block, cur_words = b, [word]
        else:
            cur_words.append(word)
    if cur_block is not None:
        raw[cur_block] = key(cur_words)
    bad = {b: s for b, s in raw.items() if s not in canon}
    if bad:
        raise ValueError(f"unmatched {kind} labels: {bad}")
    return {b: canon[s] for b, s in raw.items()}


def _assign(tokens: list[str], what: str, serial: int, issues: list[dict]) -> dict[str, str | None]:
    out: dict[str, str | None] = {"plain": None, "round": None, "curly": None}
    for t in tokens:
        kind, inner = strip_brackets(t)
        if out[kind] is not None:
            issues.append({"serial_no": serial, "field": what, "issue": f"duplicate {kind} token '{t}'"})
            continue
        out[kind] = inner
    return out


def parse_table7(pdf: pdfplumber.PDF, sectors: list[str], states: list[str]) -> tuple[pd.DataFrame, list[dict]]:
    blocks: list[Block] = []
    stray: list[tuple[int, dict]] = []
    total_seen = False
    for pno in TABLE7_PDF_PAGES:
        page = pdf.pages[pno - 1]
        words = sorted(_body_words(page), key=lambda w: (w["top"], w["x0"]))
        tot = [w["top"] for w in words if w["text"] == "Total" and float(w["x0"]) < T7_NAME_MAX]
        if tot:
            total_seen = True
            words = [w for w in words if w["top"] < min(tot) - 2]
        anchors = sorted(((float(w["top"]), int(w["text"])) for w in words
                          if _t7_column(w) == "sl" and w["text"].isdigit()))
        previous = blocks[-1] if blocks else None  # last block of the earlier pages
        page_blocks = [Block(serial=s, pdf_page=pno, top=t) for t, s in anchors]
        blocks.extend(page_blocks)
        for w in words:
            col = _t7_column(w)
            if col == "sl" and w["text"].isdigit():
                continue
            owner = None
            for b in page_blocks:
                if b.top - 2.5 <= float(w["top"]):
                    owner = b
            if owner is None:  # above the first serial on this page: continuation of the previous block
                owner = previous
            if owner is None:
                stray.append((pno, w))
                continue
            owner.add(col, pno, w)
    if not total_seen:
        raise ValueError("Table 7 Total row not found")

    # state / sector streams
    def stream(col: str):
        s = []
        for i, b in enumerate(blocks):
            for page, top, x0, text in sorted(b.cols.get(col, []), key=lambda t: (t[0], t[1], t[2])):
                s.append((i, page == b.pdf_page and abs(top - b.top) < 2.5, text))
        return s
    state_starts = _segment_labels(stream("state"), states, "state")
    sector_starts = _segment_labels(stream("sector"), sectors, "sector")

    issues: list[dict] = [{"serial_no": None, "field": "layout", "issue": f"stray word on page {p}: {w['text']}"}
                          for p, w in stray]
    rows = []
    state = sector = None
    for i, b in enumerate(blocks):
        if i in state_starts:
            state = state_starts[i]
            sector = None
        if i in sector_starts:
            sector = sector_starts[i]
        name_lines = _lines(b.cols.get("name", []))
        code = agency = None
        if len(name_lines) >= 3 and CODE_RE.match(name_lines[-1]) and re.fullmatch(r"\(.+\)", name_lines[-2]):
            code = CODE_RE.match(name_lines[-1]).group(1)
            agency = name_lines[-2][1:-1].strip()
            name = " ".join(name_lines[:-2])
        else:
            name = " ".join(name_lines)
            issues.append({"serial_no": b.serial, "field": "project_id/agency", "issue": f"lines: {name_lines[-3:]}"})

        def toks(col):
            return [t[3] for t in sorted(b.cols.get(col, []), key=lambda t: (t[0], t[1], t[2]))]
        appr = toks("approval")
        comm = _assign(toks("commissioning"), "commissioning", b.serial, issues)
        cost = _assign(toks("cost"), "cost", b.serial, issues)
        exp = toks("expenditure")
        prog = toks("progress")
        for what, tk in (("approval", appr), ("expenditure", exp), ("progress", prog)):
            if len(tk) != 1:
                issues.append({"serial_no": b.serial, "field": what, "issue": f"expected 1 token, got {tk}"})

        def safe(fn, s, what):
            if s is None:
                return None
            try:
                return fn(s)
            except ValueError as e:
                issues.append({"serial_no": b.serial, "field": what, "issue": str(e)})
                return None
        rows.append({
            "serial_no": b.serial,
            "pdf_page": b.pdf_page,
            "printed_page": b.pdf_page - PRINTED_OFFSET,
            "project_name": name,
            "agency": agency,
            "project_id": code,
            "sector": sector,
            "state": state,
            "date_of_approval": safe(parse_month_year, appr[0] if appr else None, "date_of_approval"),
            "original_completion": safe(parse_month_year, comm["plain"], "original_completion"),
            "revised_completion": safe(parse_month_year, comm["round"], "revised_completion"),
            "anticipated_completion": safe(parse_month_year, comm["curly"], "anticipated_completion"),
            "original_cost_cr": safe(parse_number, cost["plain"], "original_cost_cr"),
            "revised_cost_cr": safe(parse_number, cost["round"], "revised_cost_cr"),
            "anticipated_cost_cr": safe(parse_number, cost["curly"], "anticipated_cost_cr"),
            "cumulative_expenditure_cr": safe(parse_number, exp[0] if exp else None, "cumulative_expenditure_cr"),
            "physical_progress_pct": safe(parse_number, prog[0] if prog else None, "physical_progress_pct"),
        })
        for k, v in (("commissioning", comm), ("cost", cost)):
            for kind in ("plain", "round", "curly"):
                if v[kind] is None:
                    issues.append({"serial_no": b.serial, "field": f"{k}:{kind}", "issue": "token missing"})
    return pd.DataFrame(rows), issues


# ---------------------------------------------------------------- Table 6
def parse_table6_codes(pdf: pdfplumber.PDF) -> pd.DataFrame:
    """Project codes listed in Table 6 (North-East region), with their PDF page."""
    out = []
    for pno in TABLE6_PDF_PAGES:
        for w in _body_words(pdf.pages[pno - 1]):
            if T6_NAME_MIN <= float(w["x0"]) < T6_NAME_MAX:
                m = CODE_RE.match(w["text"])
                if m:
                    out.append({"project_id": m.group(1), "pdf_page": pno})
    return pd.DataFrame(out)


def parse_total_row(pdf: pdfplumber.PDF, pno: int) -> dict:
    """The 'Total' row printed at the end of a project list: original cost, cumulative
    expenditure, and the anticipated cost on the following '{...}' line (Rs crore).
    (Table 6 prints serials glued to names, e.g. '2254 LANE' = serial 225, so its
    totals, not its serials, are used to validate it.)"""
    lines = (pdf.pages[pno - 1].extract_text() or "").splitlines()
    for i, ln in enumerate(lines):
        m = re.fullmatch(r"Total ([\d,]+\.\d+) ([\d,]+\.\d+)", ln.strip())
        if m:
            ant = re.fullmatch(r"\{([\d,\.]+)\}", lines[i + 2].strip())
            return {"original_cost": parse_number(m.group(1)), "cumulative_expenditure": parse_number(m.group(2)),
                    "anticipated_cost": parse_number(ant.group(1)) if ant else None, "pdf_page": pno}
    raise ValueError(f"no Total row on PDF page {pno}")


# ---------------------------------------------------------------- entry point
def parse_pdf(path: Path | str) -> dict:
    with pdfplumber.open(str(path)) as pdf:
        t1 = parse_overview(pdf, TABLE1_PDF_PAGES)
        t2 = parse_overview(pdf, TABLE2_PDF_PAGES)
        sectors = [n for n in t1["name"] if n != "Total"]
        states = [n for n in t2["name"] if n != "Total"]
        t7, issues = parse_table7(pdf, sectors, states)
        t6 = parse_table6_codes(pdf)
        t6_total = parse_total_row(pdf, TABLE6_PDF_PAGES[-1])
        t7_total = parse_total_row(pdf, TABLE7_PDF_PAGES[-1])
        n_pages = len(pdf.pages)
    return {"table1": t1, "table2": t2, "table7": t7, "table6_codes": t6, "table6_total": t6_total,
            "table7_total": t7_total, "issues": issues, "n_pages": n_pages}
