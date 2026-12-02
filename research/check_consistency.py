"""Verify research outputs: ``python -m research.check_consistency``.

1. Required files exist and are non-empty (results + every figure as PNG and PDF).
2. Every value and 95% CI in results/summary.md equals its source file (same formatting).
3. results/tables.tex is byte-identical to a fresh render from the source files, and every
   printed CI bracket matches a CI stored in a source file.
Exits non-zero on any failure.
"""
from __future__ import annotations

import json
import re
import sys

import pandas as pd

from . import tables
from .common import FIGURES, RESULTS
from .summary import _csv_query, _get, fmt

REQUIRED = ["ablation_recourse.json", "confidence_intervals.json", "runtime.json", "effort_fairness.json",
            "tables.tex", "summary.md", "frontier.json", "conformal_mondrian.json"]
FIGURE_NAMES = ["auc_benchmark", "calibration_curve", "conformal_coverage", "decision_curve", "tier_delay_rate",
                "advice_validity_effort", "risk_vs_effort", "robustness", "stability", "shap_summary", "fixfirst_curve",
                "fixfirst_capacity", "learning_curve", "lodo_auc", "ablation_recourse", "effort_fairness",
                "effort_robustness_frontier"]


def _value(src: str):
    f, path = src.split(":", 1)
    return _csv_query(f, path) if f.endswith(".csv") else _get(f, path)


def check_files() -> list[str]:
    errs = []
    for f in REQUIRED:
        p = RESULTS / f
        if not p.is_file() or p.stat().st_size == 0:
            errs.append(f"missing or empty: results/{f}")
    for n in FIGURE_NAMES:
        for ext in ("png", "pdf"):
            p = FIGURES / f"{n}.{ext}"
            if not p.is_file() or p.stat().st_size == 0:
                errs.append(f"missing or empty: figures/{n}.{ext}")
    return errs


def check_summary() -> tuple[int, list[str]]:
    errs, n = [], 0
    for line in (RESULTS / "summary.md").read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or line.startswith("| Metric |"):
            continue
        cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line.strip()[1:-1])]
        if len(cells) != 5 or not cells[3].startswith("`"):
            errs.append(f"summary.md row not parseable as 5 cells: {line[:120]}")
            continue
        metric, value, ci, src, ci_src = cells
        n += 1
        got = fmt(_value(src.strip("`")))
        if got != value:
            errs.append(f"summary.md '{metric}': {value} != source {got} ({src})")
        if ci_src != "—":
            f, path = ci_src.strip("`").split(":", 1)
            d = json.loads((RESULTS / f).read_text())
            for k in path.split("|"):
                d = d[int(k)] if isinstance(d, list) else d[k]
            exp = f"[{d['ci_low']:.4f}, {d['ci_high']:.4f}]"
            if exp != ci:
                errs.append(f"summary.md '{metric}': CI {ci} != source {exp}")
    return n, errs


def _ci_pairs() -> list[tuple[float, float]]:
    pairs = []

    def walk(o):
        if isinstance(o, dict):
            if "ci_low" in o and "ci_high" in o and o["ci_low"] is not None:
                pairs.append((float(o["ci_low"]), float(o["ci_high"])))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    for f in ("confidence_intervals.json", "effort_fairness.json", "frontier.json", "conformal_mondrian.json"):
        walk(json.loads((RESULTS / f).read_text()))
    tr = pd.read_csv(RESULTS / "tier_rates.csv")
    pairs += [(float(a), float(b)) for a, b in zip(tr.ci_low, tr.ci_high)]
    return pairs


def check_tables() -> tuple[int, list[str]]:
    errs = []
    text = (RESULTS / "tables.tex").read_text(encoding="utf-8")
    if tables.render() != text:
        errs.append("tables.tex differs from a fresh render of the source files")
    pairs = _ci_pairs()
    brackets = re.findall(r"\[(-?\d+\.\d+), (-?\d+\.\d+)\]", text)
    for lo, hi in brackets:
        d = len(lo.split(".")[1])
        if not any(f"{a:.{d}f}" == lo and f"{b:.{d}f}" == hi for a, b in pairs):
            errs.append(f"tables.tex CI [{lo}, {hi}] not found in any source CI")
    return len(brackets), errs


def check_mospi() -> list[str]:
    """Run the official-report (MoSPI) checks too, when those studies have been run."""
    if not (RESULTS / "mospi" / "validation.json").is_file():
        print("MoSPI studies: not run (python -m research.mospi.run_all), skipped")
        return []
    import io
    from contextlib import redirect_stdout

    from .mospi import check as mospi_june, check_oct2026 as mospi_oct
    errs = []
    for name, mod in (("MoSPI June 2024", mospi_june), ("MoSPI October 2026 + paper tables", mospi_oct)):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = mod.main()
        lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        print(f"{name}: " + ("passed" if rc == 0 else "FAILED") + f" ({mod.__name__})")
        errs += [f"{name}: {ln.removeprefix('FAIL: ')}" for ln in lines if ln.startswith("FAIL:")]
        if rc and not any(ln.startswith("FAIL:") for ln in lines):
            errs.append(f"{name}: check exited with {rc}")
    return errs


def main() -> int:
    errs = check_files()
    n_sum, e = check_summary()
    errs += e
    n_ci, e = check_tables()
    errs += e
    print(f"files checked: {len(REQUIRED)} results files, {2 * len(FIGURE_NAMES)} figure files")
    print(f"summary.md rows checked against sources: {n_sum}")
    print(f"tables.tex CI brackets checked against sources: {n_ci}; full re-render compared byte-for-byte")
    errs += check_mospi()
    for x in errs:
        print("FAIL:", x)
    print("ALL CHECKS PASSED" if not errs else f"{len(errs)} CHECK(S) FAILED")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
