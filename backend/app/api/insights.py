"""Dashboard KPIs, analytics (rates with CIs), data check, fix-first prioritisation, research results."""
from __future__ import annotations

import json
from functools import lru_cache

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from bhoomiguard import config as C
from bhoomiguard.data import dataset_sha256, load_dataset, target
from bhoomiguard.datacheck import dataset_report
from bhoomiguard.prioritise import Item, select as pselect

from ..core.config import get_settings
from ..core.errors import AppError
from ..db import Batch, Prediction, User, get_db
from ..deps import ANY_ROLE
from ..schemas import PrioritiseIn
from ..services import app_settings
from ..services.registry import active_bundle

router = APIRouter(prefix="/api", tags=["insights"])


@lru_cache(maxsize=2)
def _report(sha: str, origin: str) -> dict:
    return dataset_report(load_dataset(), origin)


def data_report() -> dict:
    return _report(dataset_sha256(), app_settings.app_config().get("data_origin_note", ""))


@router.get("/data/check")
def data_check(_: User = Depends(ANY_ROLE)) -> dict:
    rep = data_report()
    return {**rep, "data_path": str(C.DATA_PATH.relative_to(C.PROJECT_ROOT)) if C.DATA_PATH.is_relative_to(C.PROJECT_ROOT) else str(C.DATA_PATH),
            "data_sha256": dataset_sha256()}


def _rates_message(test: dict, what: str) -> str:
    if test["distinguishable_at_0_05"]:
        size = ("a negligible effect (V < 0.1): colours exaggerate small differences"
                if test["cramers_v"] < 0.1 else "a non-trivial effect")
        return (f"Delay rates differ across {what} (chi-square p = {test['p_value']:.3g}), but Cramer's V = "
                f"{test['cramers_v']:.3f} is {size}.")
    return (f"Delay rates across {what} are NOT statistically distinguishable (chi-square p = {test['p_value']:.3g}, "
            f"Cramer's V = {test['cramers_v']:.3f}); map colours should not be read as real differences.")


@router.get("/analytics/rates")
def rates(_: User = Depends(ANY_ROLE)) -> dict:
    rep = data_report()
    return {
        "overall_rate": rep["class_balance"]["delay_rate"], "n": rep["n_rows"],
        "district": {"rows": rep["per_district"], "test": rep["district_test"],
                     "message": _rates_message(rep["district_test"], "districts")},
        "stage": {"rows": rep["per_stage"], "test": rep["stage_test"],
                  "message": _rates_message(rep["stage_test"], "stages"), "warnings": rep["stage_warnings"]},
        "source": f"{C.DATA_KIND} (Data/land_acquisition_delay_dataset_10000.csv; Data/PROVENANCE.md)",
    }


def _research(name: str):
    p = get_settings().results_dir / name
    if not p.is_file():
        raise AppError(404, "research_missing", f"{name} not found; run `make research` first")
    return json.loads(p.read_text()) if name.endswith(".json") else p


@router.get("/analytics/bottlenecks")
def bottlenecks(_: User = Depends(ANY_ROLE)) -> dict:
    import pandas as pd
    blk = pd.read_csv(_research("bottlenecks.csv"))
    shap_stage = pd.read_csv(_research("bottleneck_shap_by_stage.csv"))
    meta = _research("bottlenecks.json")
    return {"meta": meta, "factors": blk.to_dict(orient="records"),
            "shap_by_stage": shap_stage.to_dict(orient="records")}


@router.get("/dashboard")
def dashboard(_: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> dict:
    mv, b = active_bundle(db)
    rep = data_report()
    total = db.scalar(select(func.count(Prediction.id))) or 0
    flagged = db.scalar(select(func.count(Prediction.id)).where(Prediction.flagged.is_(True))) or 0
    uncertain = db.scalar(select(func.count(Prediction.id)).where(Prediction.conformal_label == "uncertain")) or 0
    outcomes = db.scalar(select(func.count(Prediction.id)).where(Prediction.outcome.is_not(None))) or 0
    tiers = dict(db.execute(select(Prediction.risk_tier, func.count(Prediction.id)).group_by(Prediction.risk_tier)).all())
    last_batch = db.scalar(select(Batch).order_by(Batch.id.desc()))
    test = b.c["metrics"]["test"]
    recent = db.scalars(select(Prediction).order_by(Prediction.id.desc()).limit(8)).all()
    return {
        "dataset": {"n_rows": rep["n_rows"], "delay_rate": rep["class_balance"]["delay_rate"],
                    "n_districts": rep["n_districts"], "sha256": dataset_sha256()},
        "model": {"version": mv.version, "name": b.metadata["model_label"], "calibration": b.c["calibration"]["chosen"],
                  "cv": b.c["metrics"]["cv"], "test_auc": test["auc"], "test_brier": test["brier"], "test_ece": test["ece"],
                  "conformal_coverage": test["conformal"]["coverage"], "threshold": b.c["default_threshold"]["threshold"],
                  "trained_at": b.metadata["trained_at"], "n_feedback_rows": b.metadata["n_feedback_rows"]},
        "settings": app_settings.get_all(db),
        "predictions": {"total": total, "flagged": flagged, "uncertain": uncertain, "with_outcome": outcomes,
                        "tiers": tiers},
        "drift": ({"batch_id": last_batch.id, "level": (last_batch.drift or {}).get("overall_level"),
                   "max_psi": (last_batch.drift or {}).get("max_psi"),
                   "warnings": (last_batch.drift or {}).get("warnings", [])} if last_batch else None),
        "recent": [{"id": p.id, "project_id": p.project_id, "district": p.district, "probability": p.probability,
                    "risk_tier": p.risk_tier, "flagged": p.flagged, "created_at": p.created_at} for p in recent],
    }


def portfolio(db: Session, batch_id: int | None) -> tuple[list[Item], dict[str, dict], int]:
    """Latest flagged assessment per project with computed advice (optionally one batch)."""
    stmt = select(Prediction).where(Prediction.flagged.is_(True))
    if batch_id is not None:
        stmt = stmt.where(Prediction.batch_id == batch_id)
    rows = db.scalars(stmt.order_by(Prediction.id)).all()
    latest: dict[str, Prediction] = {}
    for r in rows:
        latest[r.project_id or f"pred-{r.id}"] = r
    items, info, pending = [], {}, 0
    for key, r in latest.items():
        if not r.recourse:
            pending += 1
            continue
        rec = r.recourse
        items.append(Item(id=key, risk=rec["original_risk"], new_risk=rec["new_risk"], effort=rec["effort"],
                          valid=rec["valid"]))
        info[key] = {"prediction_id": r.id, "project_id": r.project_id, "district": r.district,
                     "stage": r.current_stage, "risk": rec["original_risk"], "new_risk": rec["new_risk"],
                     "effort": rec["effort"], "valid": rec["valid"],
                     "actions": [f"{a['label']}: {a['current']:g} -> {a['proposed']:g}" for a in rec["actions"]],
                     "stability": (r.stability or {}).get("badge")}
    return items, info, pending


@router.post("/prioritise")
def prioritise(body: PrioritiseIn, _: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> dict:
    items, info, pending = portfolio(db, body.batch_id)
    ff = pselect(items, body.capacity, body.effort_budget, "fix_first")
    ro = pselect(items, body.capacity, body.effort_budget, "risk_only")
    return {
        "n_flagged_with_advice": len(items), "n_pending_advice": pending, "capacity": body.capacity,
        "effort_budget": body.effort_budget,
        "fix_first": {**ff, "projects": [info[i] for i in ff["selected"]]},
        "risk_only": {**ro, "projects": [info[i] for i in ro["selected"]]},
        "note": "Delays averted are model-estimated (sum of risk reductions), not guaranteed outcomes.",
    }


@router.get("/research/summary")
def research_summary(_: User = Depends(ANY_ROLE)) -> dict:
    s = get_settings().results_dir
    out = {}
    for name in ("run_manifest.json", "advice_audit.json", "fixfirst.json", "stability.json", "monotone.json",
                 "lodo.json", "conformal.json", "calibration.json", "decision.json", "cv_selection.json"):
        p = s / name
        out[name.removesuffix(".json")] = json.loads(p.read_text()) if p.is_file() else None
    md = s / "summary.md"
    out["summary_md"] = md.read_text() if md.is_file() else None
    figs = get_settings().figures_dir
    out["figures"] = sorted(p.stem for p in figs.glob("*.png")) if figs.is_dir() else []
    return out


@router.get("/research/figures/{name}")
def research_figure(name: str, _: User = Depends(ANY_ROLE)) -> FileResponse:
    figs = get_settings().figures_dir.resolve()
    p = (figs / f"{name}.png").resolve()
    if p.parent != figs or not p.is_file():
        raise AppError(404, "not_found", f"Figure '{name}' not found")
    return FileResponse(p, media_type="image/png")


#: Official-report (MoSPI) validation studies: URL key -> sub-folder of results/mospi and figures/mospi.
OFFICIAL_STUDIES = {"june2024": "", "oct2026": "oct2026", "oct2026_nyd": "oct2026_not_yet_due"}
OFFICIAL_FIGURES = ("snapshot_check", "reliability", "risk_ranking", "conformal_coverage", "loso_auc", "shap_summary")


@router.get("/research/official")
def research_official(_: User = Depends(ANY_ROLE)) -> dict:
    """Validation of the prediction layer on the two official MoSPI Flash Reports (paper Tables II and IX).

    Read-only: serves ``results/mospi/paper_tables.json`` (every value with its source file) and the
    June-2024-vs-October-2026 comparison. The production land-acquisition model is not applied to
    these reports; they have different fields and no actionable ones.
    """
    base = get_settings().results_dir / "mospi"
    p = base / "paper_tables.json"
    if not p.is_file():
        raise AppError(404, "research_missing",
                       "Official-report results not found; run `python -m research.mospi.run_all --study all`")
    out = json.loads(p.read_text(encoding="utf-8"))
    cmp_path = base / "oct2026" / "comparison_with_june2024.json"
    cmp = json.loads(cmp_path.read_text(encoding="utf-8")) if cmp_path.is_file() else None
    out["june2024_label_diagnostic"] = (cmp or {}).get("june2024_label_diagnostic")
    figs = get_settings().figures_dir / "mospi"
    out["figures"] = {k: [n for n in OFFICIAL_FIGURES if (figs / sub / f"{n}.png").is_file()]
                      for k, sub in OFFICIAL_STUDIES.items()}
    return out


@router.get("/research/official/figures/{study}/{name}")
def research_official_figure(study: str, name: str, _: User = Depends(ANY_ROLE)) -> FileResponse:
    if study not in OFFICIAL_STUDIES or name not in OFFICIAL_FIGURES:
        raise AppError(404, "not_found", f"Figure '{study}/{name}' not found")
    p = get_settings().figures_dir / "mospi" / OFFICIAL_STUDIES[study] / f"{name}.png"
    if not p.is_file():
        raise AppError(404, "not_found", f"Figure '{study}/{name}' not found")
    return FileResponse(p, media_type="image/png")


@router.get("/analytics/delay-by")
def delay_by(field: str, _: User = Depends(ANY_ROLE)) -> dict:
    """Observed delay rate by any categorical feature (district or stage)."""
    if field not in C.CATEGORICAL:
        raise AppError(422, "validation_error", f"field must be one of {C.CATEGORICAL}")
    from bhoomiguard.stats import rate_table
    df = load_dataset()
    return {"field": field, "rows": rate_table(df, field, target(df))}
