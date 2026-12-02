"""Paths and I/O for the MoSPI real-data studies.

Two studies share the experiment, figure and I/O code:

* ``june2024`` (default): Flash Report June 2024 -> results/mospi, figures/mospi
* ``oct2026``: PAIMANA Flash Report October 2026 -> results/mospi/oct2026, figures/mospi/oct2026
* ``oct2026_nyd``: the same report, projects not yet due at the report date only
  -> results/mospi/oct2026_not_yet_due, figures/mospi/oct2026_not_yet_due
* ``june2024_unified``: the June 2024 list labelled with the October 2026 rule (sensitivity analysis)
  -> results/mospi/june2024_unified_label, figures/mospi/june2024_unified_label

``use(name)`` selects the active study; ``results_dir()`` / ``figures_dir()`` and the
save/load helpers follow it. The module-level ``PDF_PATH``, ``CSV_PATH``, ``RESULTS`` and
``FIGURES`` constants always refer to the June 2024 study.
"""
from __future__ import annotations

import importlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from bhoomiguard import config as C

from ..common import _clean

ROOT = C.PROJECT_ROOT
PDF_PATH = ROOT / "Data" / "mospi" / "Flashreport_June_2024.pdf"
CSV_PATH = ROOT / "Data" / "mospi" / "mospi_projects_june2024.csv"
SOURCE_URL = "https://mospi.gov.in/sites/default/files/publication_reports/Flashreport_June_2024.pdf"
RESULTS = C.RESULTS_DIR / "mospi"
FIGURES = C.FIGURES_DIR / "mospi"
SEED = C.SEED
log = logging.getLogger("research.mospi")


@dataclass(frozen=True)
class Study:
    name: str
    pdf_path: Path
    csv_path: Path
    results: Path
    figures: Path
    dataset_module: str          # module providing load/modelling_frame/features/target and feature lists
    # Bibliographic metadata of the source report (used only for the paper's data-source table).
    edition: str = ""
    compiled_from: str = ""
    status_as_of: str = ""


#: The June 2024 edition number (464th) is taken from MoSPI's publication list; it is not in the
#: PDF's text layer. The October 2026 edition (492nd) and its compilation note are printed on
#: PDF pages 1-2 of that report (checked in tests/test_mospi_paper.py).
_JUNE = dict(edition="464th", compiled_from="not stated", status_as_of="30 June 2024")
_OCT = dict(edition="492nd", compiled_from="PAIMANA portal", status_as_of="October 2026")


STUDIES = {
    "june2024": Study("june2024", PDF_PATH, CSV_PATH, RESULTS, FIGURES, "research.mospi.dataset", **_JUNE),
    "oct2026": Study("oct2026", ROOT / "Data" / "mospi" / "FlashReport_October_2026.pdf",
                     ROOT / "Data" / "mospi" / "mospi_projects_oct2026.csv",
                     RESULTS / "oct2026", FIGURES / "oct2026", "research.mospi.dataset_oct2026", **_OCT),
    "oct2026_nyd": Study("oct2026_nyd", ROOT / "Data" / "mospi" / "FlashReport_October_2026.pdf",
                         ROOT / "Data" / "mospi" / "mospi_projects_oct2026.csv",
                         RESULTS / "oct2026_not_yet_due", FIGURES / "oct2026_not_yet_due",
                         "research.mospi.dataset_oct2026_nyd", **_OCT),
    # Sensitivity analysis: the June 2024 list labelled with the October 2026 rule (same CSV, own folders).
    "june2024_unified": Study("june2024_unified", PDF_PATH, CSV_PATH, RESULTS / "june2024_unified_label",
                              FIGURES / "june2024_unified_label", "research.mospi.dataset_june2024_unified",
                              **_JUNE),
}
_active = ["june2024"]


def use(name: str) -> Study:
    if name not in STUDIES:
        raise KeyError(f"unknown study {name!r}; choose from {sorted(STUDIES)}")
    _active[0] = name
    return STUDIES[name]


def current() -> Study:
    return STUDIES[_active[0]]


def dataset():
    return importlib.import_module(current().dataset_module)


def results_dir() -> Path:
    return current().results


def figures_dir() -> Path:
    return current().figures


def _rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def setup_logging() -> None:
    results_dir().mkdir(parents=True, exist_ok=True)
    figures_dir().mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    root = logging.getLogger()
    for h in list(root.handlers):       # re-point the file handler when the study changes
        if isinstance(h, logging.FileHandler):
            root.removeHandler(h)
            h.close()
    logging.basicConfig(level=logging.INFO, format=fmt, force=True,
                        handlers=[logging.StreamHandler(), logging.FileHandler(results_dir() / "log.txt", mode="a")])
    for noisy in ("matplotlib", "PIL", "shap", "numba", "pdfminer"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def save_json(name: str, obj: Any) -> Path:
    results_dir().mkdir(parents=True, exist_ok=True)
    path = results_dir() / name
    path.write_text(json.dumps(_clean(obj), indent=2), encoding="utf-8")
    log.info("wrote %s", _rel(path))
    return path


def load_json(name: str) -> Any:
    return json.loads((results_dir() / name).read_text(encoding="utf-8"))


def save_csv(name: str, df: pd.DataFrame) -> Path:
    results_dir().mkdir(parents=True, exist_ok=True)
    path = results_dir() / name
    df.to_csv(path, index=False)
    log.info("wrote %s", _rel(path))
    return path
