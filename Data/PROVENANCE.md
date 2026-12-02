# Data provenance

## `land_acquisition_delay_dataset_10000.csv`: synthetic benchmark

| | |
|---|---|
| Rows / columns | 10,000 / 16 (project identifier, 14 features, binary label `delay_status`) |
| SHA-256 | `8bf313535b947c9723cbadd5b555aa924d0e3d0962000cecfe0d0378e4388ac0` (checked by `bhoomiguard.data.dataset_sha256`, recorded in `results/run_manifest.json`) |
| Obtained from | the public repository this project extends: https://github.com/adarshdubey301/BhoomiGuard-AI |
| Original source | **unknown**. No original source, collection protocol or generating script could be identified, and the repository documents none. |
| Classification | **synthetic**: an artificial benchmark with an unknown generating process. The 20 district names correspond to districts of Gujarat, India; that does not make the records real. |

Consequences, applied throughout the code, the app and the paper:

1. Results on this file show how the methods behave on artificial data. They cannot establish delay
   rates, causes or remedies of real projects.
2. Relationships in it, such as the strong stage effect, may be artefacts of the generator.
3. "Delays averted" are changes in the predictions of a model trained on the same artificial data.
4. External validity is untested. The recourse, risk-tier and fix-first results have no real-data validation,
   because the official reports below contain no field an officer can change.

The file is never modified, resampled or augmented; every result computed from it uses seed 42.

## `mospi/`: official data (primary evidence for the prediction layer)

| File | Source |
|---|---|
| `Flashreport_June_2024.pdf` | MoSPI Flash Report on Central Sector Infrastructure Projects (Rs 150 crore and above), June 2024, 464th report: https://mospi.gov.in/sites/default/files/publication_reports/Flashreport_June_2024.pdf |
| `FlashReport_October_2026.pdf` | MoSPI PAIMANA Flash Report, October 2026, 492nd report, generated from the PAIMANA portal (https://paimana-proj.mospi.gov.in) |
| `mospi_projects_june2024.csv`, `mospi_projects_oct2026.csv` | project lists extracted from the PDFs by `research/mospi/extract*.py`; validated against each report's own sector and state totals |

The PDFs are used exactly as published; their SHA-256 hashes are in `results/mospi/provenance.json` and
`results/mospi/oct2026/provenance.json`. Labels derived from them are schedule status at the report date, not final outcomes.
