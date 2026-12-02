"""Run a MoSPI real-data study: ``python -m research.mospi.run_all [--study NAME]`` (PYTHONPATH=backend).

Studies (see ``common.STUDIES``):
  june2024     (default) Flash Report June 2024 -> results/mospi, figures/mospi
  oct2026      PAIMANA Flash Report October 2026 -> results/mospi/oct2026
  oct2026_nyd  October 2026, projects not yet due at the report date -> results/mospi/oct2026_not_yet_due
  june2024_unified  June 2024 labelled with the October 2026 rule (sensitivity analysis)
               -> results/mospi/june2024_unified_label
  all          oct2026, oct2026_nyd, june2024_unified, the June-vs-October comparison, then the paper
               tables (june2024 is not re-run)
  paper        only rebuild the comparison (results/mospi/oct2026/comparison_with_june2024.*) and
               results/mospi/paper_tables.{json,md,tex} from the saved results folders

Steps: extract (PDF -> CSV + validation), experiments, figures, tables, summary.
``--skip-extract`` reuses the extracted CSV; ``--figures-only`` rebuilds figures/tables/summary;
``--only-snapshot`` reruns only the deadline-rule diagnostic, ``--only-elapsed`` only the elapsed-time
baselines on the not-yet-due test projects, ``--only-pool`` only the candidate-pool check (decision tree
and SVC added to the CV benchmark), ``--only-coverage`` only the finite-sample conformal coverage check
(conformal_check.json); each then rebuilds figures/tables/summary.
"""
from __future__ import annotations

import argparse
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version

from . import common, experiments, figures
from .common import SEED, log, save_json, setup_logging


def _steps(study: str):
    if study == "june2024":
        from . import extract, summary, tables
        return extract.run, tables.make_all, summary.make
    from . import extract_oct2026, summary_oct2026, tables_oct2026
    extract_fn = extract_oct2026.run if study == "oct2026" else None   # nyd / unified reuse an extracted CSV
    return extract_fn, tables_oct2026.make_all, summary_oct2026.make


def run_study(study: str, skip_extract: bool = False, figures_only: bool = False, only_snapshot: bool = False,
              only_elapsed: bool = False, only_pool: bool = False, only_coverage: bool = False) -> dict:
    common.use(study)
    setup_logging()
    extract_fn, tables_fn, summary_fn = _steps(study)
    t_all = time.perf_counter()
    timings: dict = {}
    partial = only_snapshot or only_elapsed or only_pool or only_coverage
    if partial and not figures_only:
        if only_snapshot:
            timings.update(experiments.run_snapshot())
        if only_elapsed:
            timings.update(experiments.run_elapsed())
        if only_pool:
            timings.update(experiments.run_pool())
        if only_coverage:
            timings.update(experiments.run_coverage_check())
    elif not figures_only:
        if extract_fn and not skip_extract:
            t0 = time.perf_counter()
            extract_fn()
            timings["extract"] = time.perf_counter() - t0
        timings.update(experiments.run_all())
    t0 = time.perf_counter()
    figures.make_all()
    tables_fn()
    summary_fn()
    timings["figures_tables_summary"] = time.perf_counter() - t0
    libs = {p: version(p) for p in ("pdfplumber", "scikit-learn", "lightgbm", "xgboost", "shap", "numpy", "pandas")}
    args = {"skip_extract": skip_extract, "figures_only": figures_only}
    if only_snapshot:
        args["only_snapshot"] = True
    if only_elapsed:
        args["only_elapsed"] = True
    if only_pool:
        args["only_pool"] = True
    if only_coverage:
        args["only_coverage"] = True
    if study != "june2024":
        args["study"] = study
    entry = {"finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "seed": SEED, "python": platform.python_version(), "libraries": libs,
             "step_seconds": timings, "total_seconds": time.perf_counter() - t_all, "args": args}
    old_path = common.results_dir() / "run_manifest.json"
    if (partial or figures_only) and old_path.is_file():   # keep the full run's record; log the partial one
        old = common.load_json("run_manifest.json")
        history = old.pop("partial_runs", [])
        save_json("run_manifest.json", {**old, "partial_runs": history + [entry]})
    else:
        save_json("run_manifest.json", entry)
    log.info("MoSPI study %s done in %.1fs", study, time.perf_counter() - t_all)
    return timings


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", default="june2024", choices=sorted(common.STUDIES) + ["all", "paper"])
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--figures-only", action="store_true")
    ap.add_argument("--only-snapshot", action="store_true", help="rerun only the deadline-rule diagnostic")
    ap.add_argument("--only-elapsed", action="store_true",
                    help="rerun only the elapsed-time baselines on the not-yet-due test projects")
    ap.add_argument("--only-pool", action="store_true",
                    help="rerun only the candidate-pool check (decision tree and SVC on the CV folds)")
    ap.add_argument("--only-coverage", action="store_true",
                    help="rerun only the finite-sample conformal coverage check")
    args = ap.parse_args(argv)
    flags = (args.figures_only, args.only_snapshot, args.only_elapsed, args.only_pool, args.only_coverage)
    if args.study == "all":
        run_study("oct2026", args.skip_extract, *flags)
        run_study("oct2026_nyd", True, *flags)
        run_study("june2024_unified", True, *flags)
        from . import compare, paper
        compare.make()
        paper.make()
    elif args.study == "paper":
        from . import compare, paper
        setup_logging()
        compare.make()
        paper.make()
    else:
        run_study(args.study, args.skip_extract, *flags)


if __name__ == "__main__":
    main()
