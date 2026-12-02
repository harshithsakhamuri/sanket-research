"""Run the full research pipeline: ``python -m research.run_all`` (= ``make research``).

Steps run in dependency order with fixed seeds; every output lands in
``results/`` (JSON/CSV/LaTeX) and ``figures/`` (PNG/PDF).

``--mospi`` also runs the validation on the two official MoSPI Flash Reports
(``research.mospi.run_all``: June 2024, October 2026, October 2026 not yet due, June 2024 under
the October 2026 label rule, the comparison and the paper tables) after the main study.
"""
from __future__ import annotations

import argparse
import logging
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version

from bhoomiguard import config as C
from bhoomiguard.data import dataset_sha256

from . import (exp_advice, exp_benchmark, exp_bottleneck, exp_confidence, exp_data, exp_fairness, exp_fixfirst,
               exp_frontier, exp_generalisation, exp_mondrian, exp_monotone, exp_production, exp_recourse_ablation,
               exp_runtime, exp_stability)
from .common import RESULTS, get_context, load_json, save_json, setup_logging

log = logging.getLogger("research")
STEPS = [
    ("data", exp_data.run), ("benchmark", exp_benchmark.run), ("production", exp_production.run),
    ("monotone", exp_monotone.run), ("advice", exp_advice.run), ("fixfirst", exp_fixfirst.run),
    ("stability", exp_stability.run), ("generalisation", exp_generalisation.run),
    ("bottleneck", exp_bottleneck.run), ("recourse_ablation", exp_recourse_ablation.run),
    ("fairness", exp_fairness.run), ("runtime", exp_runtime.run), ("confidence", exp_confidence.run),
    ("frontier", exp_frontier.run), ("mondrian", exp_mondrian.run),
]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", help="run only these steps", choices=[s for s, _ in STEPS])
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--figures-only", action="store_true", help="rebuild figures/tables/summary from results")
    ap.add_argument("--retrain", action="store_true", help="ignore the cached production bundle")
    ap.add_argument("--ablation-fallback", action="store_true",
                    help="run ablation variant (e) only on a fixed sample (seed 42, n=300) with the full method")
    ap.add_argument("--mospi", action="store_true",
                    help="afterwards run the official MoSPI report studies (research.mospi.run_all)")
    args = ap.parse_args(argv)
    setup_logging()
    t_all = time.perf_counter()
    timings: dict[str, float] = {}
    if not args.figures_only:
        ctx = get_context(retrain=args.retrain)
        for name, fn in STEPS:
            if args.only and name not in args.only:
                continue
            t0 = time.perf_counter()
            log.info("=== step %s ===", name)
            if name == "recourse_ablation" and args.ablation_fallback:
                exp_recourse_ablation.run_fallback(ctx)
            else:
                fn(ctx)
            timings[name] = time.perf_counter() - t0
            log.info("=== step %s done in %.1fs ===", name, timings[name])
    if not args.no_figures:
        from . import figures, summary, tables
        t0 = time.perf_counter()
        figures.make_all()
        tables.make_all()
        summary.make()
        timings["figures_tables_summary"] = time.perf_counter() - t0
    libs = {p: version(p) for p in ("scikit-learn", "lightgbm", "xgboost", "shap", "numpy", "pandas", "scipy",
                                    "matplotlib", "dice-ml")}
    entry = {
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": C.SEED, "data_path": str(C.DATA_PATH.relative_to(C.PROJECT_ROOT)), "data_sha256": dataset_sha256(),
        "python": platform.python_version(), "platform": platform.platform(), "libraries": libs,
        "step_seconds": timings, "total_seconds": time.perf_counter() - t_all,
        "args": vars(args),
    }
    # A partial run (--only / --figures-only) is appended to the manifest's history
    # instead of replacing the record of the earlier runs.
    old = load_json("run_manifest.json") if (RESULTS / "run_manifest.json").is_file() else None
    if old is not None and (args.only or args.figures_only):
        history = old.pop("partial_runs", [])
        save_json("run_manifest.json", {**old, "partial_runs": history + [entry]})
    else:
        save_json("run_manifest.json", entry)
    if args.mospi:
        from .mospi import run_all as mospi_run
        mospi_flags = ["--figures-only"] if args.figures_only else []
        mospi_run.main(["--study", "june2024", *mospi_flags])
        mospi_run.main(["--study", "all", *mospi_flags])


if __name__ == "__main__":
    main()
