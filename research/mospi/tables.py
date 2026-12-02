"""IEEE-style LaTeX tables for the MoSPI study, rendered only from results/mospi (-> results/mospi/tables.tex).

Brackets are 95% percentile-bootstrap CIs (1,000 resamples of test projects, seed 42)
unless the caption says otherwise; CV rows are mean (s.d.) over 5x3 folds.
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from bhoomiguard.models import MODEL_LABELS

from .common import results_dir

log = logging.getLogger("research.mospi")


def _r(name: str):
    p = results_dir() / name
    return json.loads(p.read_text(encoding="utf-8")) if name.endswith(".json") else pd.read_csv(p)


def _esc(s) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _ci(d, nd: int = 3) -> str:
    if not d or d.get("ci_low") is None:
        return "--"
    return f"{d['estimate']:.{nd}f} [{d['ci_low']:.{nd}f}, {d['ci_high']:.{nd}f}]"


def _p(p) -> str:
    if p is None or pd.isna(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def _table(caption: str, label: str, header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    out = [r"\begin{table}[t]", r"\centering", r"\footnotesize", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(out)


def validation() -> str:
    v = _r("validation.json")
    g = v["grand_total_vs_table1"]
    rows = [["Projects extracted (Table 7)", str(v["rows"])],
            ["Serials contiguous 1..N", str(v["serials_contiguous"])],
            ["Duplicate project IDs", str(v["duplicate_project_ids"])],
            ["Sector rows matching Table 1 (count, 4 sums)", f"{v['n_sectors'] - len(v['sector_mismatches'])}/{v['n_sectors']}"],
            ["State rows matching Table 2 (count, 4 sums)", f"{v['n_states'] - len(v['state_mismatches'])}/{v['n_states']}"],
            ["Original cost, diff vs Table 1 (Rs cr)", f"{g['original_cost']['diff']:.2f}"],
            ["Anticipated cost, diff vs Table 1 (Rs cr)", f"{g['anticipated_cost']['diff']:.2f}"],
            ["Cum. expenditure, diff vs Table 1 (Rs cr)", f"{g['cumulative_expenditure']['diff']:.2f}"],
            ["Table 6 codes found in Table 7", f"{v['table6_overlap']['table6_codes_found_in_table7']}/{v['table6_overlap']['codes_in_table6']}"],
            ["Missing original completion", str(v["missing_values"]["original_completion"])],
            ["Missing anticipated completion", str(v["missing_values"]["anticipated_completion"])]]
    return _table("Extraction of the MoSPI Flash Report (June 2024) and validation against its own summary tables.",
                  "tab:mospi_validation", ["Check", "Result"], rows)


def _bench_rows(cv: dict) -> list[list[str]]:
    rows = []
    for r in cv["summary"]:
        name = MODEL_LABELS[r["model"]] + (r" $\star$" if r["model"] == cv["selected_model"] else "")
        rows.append([_esc(name)] + [f"{r[f'{m}_mean']:.3f} ({r[f'{m}_std']:.3f})"
                                    for m in ("auc", "pr_auc", "f1", "f2", "brier", "ece")])
    return rows


def benchmark() -> str:
    cv = _r("cv_sanction.json")
    return _table(f"Repeated stratified 5$\\times$3 CV on {cv['n']} MoSPI projects, sanction-time features only: "
                  r"mean (s.d.) over 15 folds. $\star$ = selected (highest mean AUC).",
                  "tab:mospi_cv", ["Model", "AUC", "PR-AUC", "F1", "F2", "Brier", "ECE"], _bench_rows(cv))


def benchmark_status() -> str:
    cv = _r("cv_status_aware.json")
    return _table("STATUS-AWARE variant (adds cumulative expenditure / original cost and physical progress as of "
                  "30 June 2024, not known at sanction): 5$\\times$3 CV, mean (s.d.).",
                  "tab:mospi_cv_status", ["Model", "AUC", "PR-AUC", "F1", "F2", "Brier", "ECE"], _bench_rows(cv))


def nb() -> str:
    cv = _r("cv_sanction.json")
    rows = [[_esc(m["metric"]), f"{m['mean_diff']:+.4f}", f"{m['t']:.2f}", _p(m["p_value"])]
            for m in cv["nadeau_bengio_top_two"]]
    return _table(f"Nadeau--Bengio corrected resampled $t$-test, {_esc(MODEL_LABELS[cv['selected_model']])} minus "
                  f"{_esc(MODEL_LABELS[cv['second_model']])} (15 folds, 14 d.o.f.).",
                  "tab:mospi_nb", ["Metric", "Mean diff.", "$t$", "$p$"], rows)


def test_metrics() -> str:
    t = _r("test_metrics.json")
    c = t["ci"]
    rows = [[k, _ci(c[key])] for k, key in (("ROC-AUC", "auc"), ("PR-AUC", "pr_auc"), ("Brier", "brier"),
                                             ("ECE", "ece"), ("F1", "f1"), ("F2", "f2"), ("Precision", "precision"),
                                             ("Recall", "recall"), ("Specificity", "specificity"),
                                             ("Flag rate", "flag_rate"), ("Expected cost / project", "expected_cost"))]
    rows.append(["Majority baseline Brier", _ci(t["majority_baseline"]["brier_ci"])])
    return _table(f"Held-out test split (n={t['n_test']}, delay rate {t['test_delay_rate']:.3f}): "
                  f"{_esc(MODEL_LABELS[t['model']])}, {t['calibration']} calibration; threshold "
                  f"{t['threshold']:.3f} minimises validation cost at miss:false-alarm = {t['cost_ratio']:g}:1.",
                  "tab:mospi_test", ["Metric", "Estimate [95\\% CI]"], rows)


def calibration() -> str:
    c = _r("calibration.json")
    rows = []
    for k in ("uncalibrated", "sigmoid", "isotonic"):
        oof = f"{c['train_oof'][k]['brier']:.4f}" if k in c.get("train_oof", {}) else "--"
        rows.append([k + (r" $\star$" if k == c["chosen"] else ""), oof, f"{c['validation'][k]['brier']:.4f}",
                     f"{c['validation'][k]['ece']:.4f}", _ci(c["test_ci"][k]["brier"], 4), _ci(c["test_ci"][k]["ece"], 4)])
    return _table(r"Calibration. Method chosen ($\star$) by training-split out-of-fold Brier; test shown for reporting only.",
                  "tab:mospi_calibration", ["Method", "Train OOF Brier", "Val. Brier", "Val. ECE", "Test Brier", "Test ECE"], rows)


def conformal() -> str:
    cf = _r("conformal.json")
    rows = []
    for k, lab in (("split", "Split"), ("mondrian", "Mondrian")):
        d = cf[k]
        rows.append([lab, _ci(d["coverage"]), _ci(d["coverage_delayed"]), _ci(d["coverage_not_delayed"]),
                     _ci(d["mean_set_size"])])
    return _table(f"Conformal prediction sets on test, $\\alpha$={cf['alpha']} (quantiles from the validation split, "
                  f"n={cf['n_calibration']}).", "tab:mospi_conformal",
                  ["Method", "Coverage", "Cov. delayed", "Cov. not delayed", "Mean set size"], rows)


def loso() -> str:
    d = _r("loso.json")
    rows = [[_esc(r["sector"].title()), str(r["n"]), f"{r['delay_rate']:.3f}", _ci(r["auc_ci"])] for r in d["per_sector"]]
    return _table(f"Leave-one-sector-out ({_esc(MODEL_LABELS[d['model']])}): train on all other sectors, "
                  "score the held-out sector. CI: bootstrap over that sector's projects.",
                  "tab:mospi_loso", ["Held-out sector", "n", "Delay rate", "AUC [95\\% CI]"], rows)


def snapshot() -> str:
    s = _r("snapshot_check.json")
    rows = [[_esc(g["group"].replace("_", " ")), str(g["n"]), f"{g['delay_rate']:.3f} [{g['ci_low']:.3f}, {g['ci_high']:.3f}]"]
            for g in s["groups"]]
    rows.append(["Rule `due by report date', test AUC", "--", _ci(s["rule_auc_test"])])
    for g, d in s["model_auc_test_by_group"].items():
        rows.append([f"Model test AUC, {_esc(g.replace('_', ' '))}", str(d["n"]), _ci(d["auc"])])
    return _table(f"Snapshot check: projects whose original completion ($\\le$ {s['report_month']}) had passed at the "
                  "report date vs not yet due. Delay-rate CIs are Wilson; AUC CIs bootstrap.",
                  "tab:mospi_snapshot", ["Group / quantity", "n", "Estimate [95\\% CI]"], rows)


ELAPSED_LABELS = {"model": "Model", "elapsed_months": "Months since approval",
                  "elapsed_share": "Share of planned duration elapsed"}


def elapsed() -> str:
    e = _r("elapsed_baseline.json")
    rows = []
    for k, lab in ELAPSED_LABELS.items():
        r = e["results"][k]
        diff = _ci(r["model_minus_baseline_auc"]) if "model_minus_baseline_auc" in r else "--"
        rows.append([lab, _ci(r["auc"]), diff, _ci(r["top10_captured"])])
    return _table(f"Not-yet-due test projects (original completion after {e['report_month']}; n={e['n_test']}, "
                  f"{e['n_delayed_test']} delayed): model vs elapsed-time baselines. Baseline direction and the fill "
                  "value for a missing approval month come from the training split; model $-$ baseline is a paired "
                  f"bootstrap. Top 10\\% = {e['top10_n']} projects, ties shared.",
                  "tab:mospi_elapsed", ["Score", "AUC [95\\% CI]", "Model $-$ score", "Top 10\\% captures"], rows)


def ranking() -> str:
    d = _r("ranking.json")
    rows = []
    for r in d["rows"]:
        lab = f"Top {r['value']:.0%}".replace("%", r"\%") if r["kind"] == "fraction" else f"Top {r['value']}"
        rows.append([lab, str(r["top_n"]), _ci(r["captured_ci"]), f"{r['random_expected_share']:.3f}",
                     _ci(r["precision_ci"])])
    return _table(f"Risk ranking on test (n={d['n_test']}, {d['n_delayed_test']} delayed): share of delayed projects "
                  "in the top N by predicted risk vs random expectation.", "tab:mospi_ranking",
                  ["Cut", "N", "Share captured", "Random", "Precision@N"], rows)


def regression() -> str:
    r = _r("regression.json")
    s = _r("status_aware.json")
    rows = [[f"Overrun months, {_esc(r['best_by_cv_mae'])}: test MAE", _ci(r["test"]["mae"], 2)],
            ["Overrun months, mean baseline: test MAE", _ci(r["test"]["mae_mean_baseline"], 2)],
            [f"Overrun months, {_esc(r['best_by_cv_mae'])}: test $R^2$", _ci(r["test"]["r2"])],
            [f"Overrun months, {_esc(r['best_by_cv_mae'])}: test Spearman", _ci(r["test"]["spearman"])],
            [f"STATUS-AWARE {_esc(MODEL_LABELS[s['model']])}: test AUC", _ci(s["test_uncalibrated"]["auc"])],
            [f"STATUS-AWARE {_esc(MODEL_LABELS[s['model']])}: test Brier", _ci(s["test_uncalibrated"]["brier"])]]
    return _table("Regression check on time overrun (months, sanction-time features) and the status-aware variant "
                  "(uncalibrated) on the same test split.", "tab:mospi_regression", ["Quantity", "Estimate [95\\% CI]"], rows)


TABLES = [validation, benchmark, nb, test_metrics, calibration, conformal, loso, snapshot, elapsed, ranking,
          regression, benchmark_status]


def render() -> str:
    head = ("% Generated by research/mospi/tables.py from results/mospi/. Do not edit by hand.\n"
            "% Requires \\usepackage{booktabs}.\n\n")
    return head + "\n".join(t() for t in TABLES)


def make_all() -> None:
    (results_dir() / "tables.tex").write_text(render(), encoding="utf-8")
    log.info("wrote results/mospi/tables.tex")
