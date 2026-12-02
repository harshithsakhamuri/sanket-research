"""Model card export (JSON + Markdown), generated only from bundle contents."""
from __future__ import annotations

from typing import Any

from . import config as C


def build(components: dict, version: int | None = None) -> dict[str, Any]:
    """Structured model card."""
    m = components["metadata"]
    test = components["metrics"]["test"]
    conf = test["conformal"]
    return {
        "model_version": version,
        "model": {"key": m["model_name"], "label": m["model_label"],
                  "hyperparameters": m["model_description"]["params"],
                  "selection_rule": m.get("selection_rule"),
                  "cv_summary": components["metrics"].get("cv")},
        "intended_use": ("Decision support for prioritising land-acquisition projects for review. "
                         "Outputs are model-estimated risks, not guarantees."),
        "data": {"path": m["data_path"], "sha256": m["data_sha256"], "split": m["split"],
                 "n_train_rows": m["n_train_rows"], "n_feedback_rows": m["n_feedback_rows"],
                 "target": "delay_status (binary Yes/No)"},
        "features": {"all": m["features"], "actionable": m["actionable"], "immutable": m["immutable"],
                     "derived": m["derived"]},
        "calibration": {"method": components["calibration"]["chosen"],
                        "selection": components["calibration"]["rule"],
                        "cv_metrics": components["calibration"]["cv_metrics"]},
        "threshold": {"default_cost_ratio": components["default_cost_ratio"],
                      **components["default_threshold"],
                      "tuned_on": "validation split"},
        "risk_tiers": components["tiers"],
        "conformal": {"alpha": conf["alpha"], "qhat": conf["qhat"],
                      "n_calibration": components["conformal"]["n_calibration"],
                      "test_coverage": conf["coverage"], "test_mean_set_size": conf["mean_set_size"]},
        "test_metrics": {k: test[k] for k in ("auc", "pr_auc", "brier", "ece")} | {
            "at_default_threshold": test["at_default_threshold"]},
        "training": {"trained_at": m["trained_at"], "seed": m["seed"], "python": m["python"],
                     "libraries": m["libraries"], "training_seconds": m["training_seconds"]},
        "limitations": [
            "This model is trained and tested on a synthetic benchmark of 10,000 records with an unknown "
            "generating process (Data/PROVENANCE.md); its numbers show how the methods behave on artificial data, "
            "not how real projects behave. The modelling pipeline (not this model) was re-fitted and validated on "
            "two official MoSPI Flash Reports, which have different fields and no actionable ones, so recourse, "
            "tiers and fix-first ranking have no real-data validation (results/mospi/paper_tables.md).",
            "Binary delay label only: no delay duration or monetary cost is modelled.",
            "Stages 'Survey' and 'Notification' are rare; estimates there are unreliable.",
            "Recourse effects are associational model estimates, not causal effects.",
        ],
    }


def to_markdown(card: dict) -> str:
    """Markdown rendering of a model card."""
    t = card["test_metrics"]
    at = t["at_default_threshold"]
    lines = [
        f"# Model card - SANKET v{card['model_version']}",
        "",
        f"**Model:** {card['model']['label']} (`{card['model']['key']}`)  ",
        f"**Selection rule:** {card['model']['selection_rule']}  ",
        f"**Trained:** {card['training']['trained_at']} (seed {card['training']['seed']})  ",
        f"**Data:** `{card['data']['path']}`, SHA-256 `{card['data']['sha256']}`  ",
        "",
        "## Intended use",
        card["intended_use"],
        "",
        "## Features",
        f"- All ({len(card['features']['all'])}): " + ", ".join(card["features"]["all"]),
        "- Actionable: " + ", ".join(f"{k} ({'+' if v > 0 else '-'})" for k, v in card["features"]["actionable"].items()),
        "- Immutable: " + ", ".join(card["features"]["immutable"]),
        "- Derived (recomputed from parcel counts): " + ", ".join(card["features"]["derived"]),
        "",
        "## Test-split metrics",
        "| Metric | Value |", "|---|---|",
        f"| ROC-AUC | {t['auc']:.4f} |", f"| PR-AUC | {t['pr_auc']:.4f} |",
        f"| Brier | {t['brier']:.4f} |", f"| ECE (10 bins) | {t['ece']:.4f} |",
        f"| Precision @ threshold | {at['precision']:.4f} |", f"| Recall @ threshold | {at['recall']:.4f} |",
        f"| F1 @ threshold | {at['f1']:.4f} |", f"| F2 @ threshold | {at['f2']:.4f} |",
        "",
        "## Decision threshold",
        f"Cost ratio (missed delay : false alarm) = {card['threshold']['default_cost_ratio']}; "
        f"threshold = {card['threshold']['threshold']:.3f} (Bayes reference {card['threshold']['bayes_threshold']:.3f}), "
        "tuned on the validation split.",
        "",
        "## Calibration",
        f"Method: {card['calibration']['method']} ({card['calibration']['selection']}).",
        "",
        "## Conformal prediction",
        f"Split conformal, alpha = {card['conformal']['alpha']}, q-hat = {card['conformal']['qhat']:.4f}, "
        f"calibration n = {card['conformal']['n_calibration']}. Test coverage = {card['conformal']['test_coverage']:.4f}, "
        f"mean set size = {card['conformal']['test_mean_set_size']:.3f}.",
        "",
        "## Risk tiers (validation-tuned)",
        f"Low < {card['risk_tiers']['low']:.3f} <= Medium < threshold <= High < {card['risk_tiers']['critical']:.3f} <= Critical",
        "",
        "## Limitations",
        *[f"- {x}" for x in card["limitations"]],
        "",
    ]
    return "\n".join(lines)
