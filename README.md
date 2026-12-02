# SANKET

Calibrated delay-risk prediction for infrastructure projects, with advice that is

- **tested**: does following the advice actually lower the model-estimated risk below the decision threshold?
- **uncertainty-aware**: calibrated probabilities plus split-conformal sets, so each prediction is *delay*, *no delay* or *uncertain*;
- **prioritised**: a fix-first ranking that tells officers with limited capacity which projects to work on first.

The two evidence bases are kept apart (see `Data/PROVENANCE.md`):

| Evidence | Data | What it can show | Command |
|---|---|---|---|
| **Prediction layer** (model selection, calibration, threshold, conformal labels) | official MoSPI Flash Reports, June 2024 and October 2026 (`Data/mospi/`) | discrimination, calibration and coverage against a deadline-only baseline, on schedule status at the report date | `make mospi` |
| **Advice layer** (recourse, advice audit, tiers, fix-first) and the app's production model | `Data/land_acquisition_delay_dataset_10000.csv`, a **synthetic benchmark** of unknown generating process | how the methods behave on artificial data; **not** evidence about real projects | `make research` |

The official reports contain no field an officer can change, so the advice layer can currently be tested only
on the synthetic benchmark. Both inputs are used exactly as obtained (never modified, regenerated or
simulated), with seed 42; every number in the paper is written to `results/` and `figures/`.

## Results (auto-generated from `results/`)

The block below is rewritten by `research/summary.py` at the end of every `make research` run.
Do not edit it by hand. `results/summary.md` lists every headline metric with the file it came from.

<!-- RESULTS:START -->
#### Official MoSPI reports (prediction layer; `results/mospi/paper_tables.md`)

- **June 2024:** 1,779 projects, delay rate 0.621; XGBoost test ROC-AUC 0.921 [0.890, 0.949], ECE 0.050, split/Mondrian coverage 0.879 / 0.893. Deadline-only rule: 0.863; paired model minus rule +0.058 [+0.034, +0.083].
- **October 2026:** 1,862 projects, delay rate 0.638; XGBoost test ROC-AUC 0.972 [0.955, 0.985], ECE 0.039, split/Mondrian coverage 0.914 / 0.928. Deadline-only rule: 0.944; paired model minus rule +0.028 [+0.010, +0.049].
- **October 2026, not yet due** (deadline rule undefined): 806 projects, delay rate 0.167; LR test ROC-AUC 0.831 [0.756, 0.899] on 162 test projects; top 10% by risk hold 3.75× the random share of rescheduled projects. But a calendar-only score, the share of the planned duration already elapsed, reaches 0.832 on the same projects (paired model minus baseline -0.001 [-0.105, +0.101]), so forward-looking skill beyond elapsed time is not shown.
- **Label rule:** June 2024 relabelled with the October 2026 rule gives test ROC-AUC 0.971 [0.954, 0.984] against 0.943 [0.919, 0.963] for the deadline-only rule (paired +0.028 [+0.009, +0.050]); the June 2024 results above are unchanged.
- Labels are schedule status at the report date, not final outcomes; recourse is not applied (no actionable fields).

#### Synthetic benchmark (all components; shows how the methods behave, not evidence about real projects)

- **Production model (chosen by CV):** Gradient boosting - mean ROC-AUC 0.8243 ± 0.0082 over repeated stratified 5×3 CV. The runner-up (XGBoost, 0.8237) is not significantly different (Nadeau-Bengio corrected t-test p = 0.678); the choice among the top models is therefore not decisive.
- **Held-out test split:** ROC-AUC 0.8218, PR-AUC 0.8161, Brier 0.1710, ECE 0.0239; calibration method `sigmoid` (chosen by nested-CV Brier; uncalibrated test Brier 0.1710).
- **Decision layer:** cost ratio 2:1 gives threshold 0.305 (tuned on validation), test recall 0.870, precision 0.634.
- **Conformal (target 90%):** test coverage 0.901 (delayed projects only: 0.881); 38.7% of test projects are labelled *uncertain*.
- **Advice audit (1300 flagged test projects, model-estimated):** our recourse clears the threshold for 100.0% at median effort 0.78; the old rules clear it for 14.9% (minimum compliance, effort 2.21) and 76.5% (backlog cleared, effort 9.50).
- **Robustness trade-off:** minimal plans sit just under the threshold, so they stay valid under only 55.5% of bootstrap retrains; a safety margin of 0.10 raises this to 90.0% at median effort 1.35 (vs 0.78).
- **Effort weights matter:** 92.8% of minimal plans use parcel acquisition (MAD scaling makes parcels cheap); weighting parcels ×5 changes the action set (mean Jaccard 0.32 vs uniform).
- **Fix-first:** under an effort budget of 2% of the total, fix-first averts 46.7 model-estimated delays vs 3.8 for risk-only ranking. Under a pure project-count capacity (N = 10) risk-only averts more (6.8 vs 1.4) but uses 72.9 effort units vs 0.4.
- **Monotone constraints:** constrained LightGBM violates monotonicity on 0.0% of feasible moves vs 14.1% unconstrained (production model: 7.6%); CV AUC 0.8252 vs 0.8213.
- **Stability:** top-1 SHAP feature agrees across retrains for 82.5% of test projects.
- **Bootstrap 95% CIs (1,000 resamples):** test AUC 0.822 [95% CI 0.804, 0.839]; conformal coverage 0.901 [95% CI 0.887, 0.914]; our advice median effort 0.78 [95% CI 0.71, 0.89]; risk-vs-effort Spearman 0.879 [95% CI 0.865, 0.892].
- **Recourse ablation (vs full method with margin 0.05: validity 100.0%, robustness 71.6%, median effort 1.01):** (a) No greedy tightening: validity 100.0%, robustness 82.3%, median effort 1.21; (b) No safety margin: validity 100.0%, robustness 51.3%, median effort 0.78; (c) No derived recomputation: validity 99.8%, robustness 67.4%, median effort 2.44; (d) No feasible directions: validity 100.0%, robustness 71.6%, median effort 1.01.
- **Runtime (13th Gen Intel(R) Core(TM) i7-13700H, Python 3.12.10, 200 projects):** our recourse 0.300 s median per project; DiCE 0.103 s; SHAP top-1 0.0057 s; NUN 0.0007 s.
- **Effort-robustness frontier (1300 flagged test projects, same 12 alternative models):** margin 0: effort 0.78, robustness 51.3%; margin 0.025: effort 0.90, robustness 62.0%; margin 0.05: effort 1.01, robustness 71.6%; margin 0.1: effort 1.35, robustness 85.9%; margin 0.15: effort 1.84, robustness 94.5%; margin 0.2: effort 2.71, robustness 98.3%. The smallest margin that matches or exceeds DiCE's robustness (0.920 [95% CI 0.913, 0.927]) is 0.15: robustness 0.945 [95% CI 0.939, 0.950] at median effort 1.84 [95% CI 1.71, 1.96], vs DiCE's median effort 3.13 [95% CI 2.89, 3.31].
- **Class-conditional (Mondrian) conformal, target 90%:** coverage for delayed projects 0.909 [95% CI 0.890, 0.926] and non-delayed 0.896 [95% CI 0.877, 0.912] (standard: 0.881 / 0.919); 40.1% labelled *uncertain* (standard: 38.7%).
- **Effort fairness:** Kruskal-Wallis across districts H = 25.81, p = 0.136, epsilon² = 0.0199 (small); across stages H = 38.65, p = 8.21e-08, epsilon² = 0.0298 (small). Unreliable groups (n < 30): none.

### Dataset limitations (from the analysis)
- **District carries almost no signal.** Delay rates differ slightly across the 20 districts (chi-square p = 0.012, Cramer's V = 0.060, a negligible effect); removing district changes CV AUC by +0.0002 (p = 0.64); leave-one-district-out AUC 0.8276 matches random CV.
- **Rare stages.** Survey has 3 projects and Notification 146 of 10000; estimates for them are unreliable.
- **Synthetic, unknown generating process** (`Data/PROVENANCE.md`): recourse, tiers and fix-first are tested only on this benchmark and have no real-data validation (the official reports contain no field an officer can change); binary label only (no delay duration, no monetary cost); advice effects are associational model estimates, not causal effects.
<!-- RESULTS:END -->

All risks, risk reductions and "delays averted" are **model-estimated**. Following a recommended
plan lowers the *model's* estimate; it is not a guarantee that a real delay is prevented.

## Repository layout

| Path | Contents |
|---|---|
| `Data/` | the one dataset (10,000 projects, 16 columns) |
| `backend/bhoomiguard/` | core library shared by the API and the research pipeline: data, models, calibration, conformal, decision layer, recourse, rules baseline, SHAP, prioritisation, drift, model card |
| `backend/app/` | FastAPI app (JWT auth, SQLite via SQLAlchemy, PDF reports, model registry) |
| `backend/config/app_config.json` | static config; `data_origin_note` (the synthetic-benchmark note) is shown on the Data check page |
| `frontend/` | React + Vite + Tailwind + Recharts + Leaflet |
| `research/` | experiments `exp_*.py`, `figures.py`, `tables.py`, `summary.py`, `run_all.py` |
| `research/mospi/` | validation on the official MoSPI Flash Reports (PDF extraction, experiments, paper tables) |
| `Data/mospi/` | the two published MoSPI PDFs and the project lists extracted from them |
| `results/` | JSON/CSV results, `tables.tex` (IEEE tables), `summary.md/csv` |
| `figures/` | PNG + PDF figures |
| `tests/` | pytest suite (runs on the real dataset) |

## Setup

Python 3.12 and Node 20+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cd frontend && npm install && cd ..
cp backend/.env.example backend/.env   # then set SECRET_KEY and the SEED_*_PASSWORD values
```

`backend/.env` holds secrets and is git-ignored. The users `admin`, `officer` and `viewer` are created
on first start-up for every `SEED_*_PASSWORD` that is set. More users can be added in Settings, or with
`python -m app.cli create-user <name> <role>` run from `backend/`.

## Run

```bash
make train      # benchmark (if not cached) -> CV-selected model -> trains + activates v1
make backend    # http://127.0.0.1:8000  (OpenAPI docs at /docs)
make frontend   # http://localhost:5173  (proxies /api to :8000)
```

Without `make`, run the same commands directly:

```bash
cd backend && python -m app.cli train && python -m uvicorn app.main:app --port 8000
cd frontend && npm run dev
```

Docker: `docker compose up --build` serves the API on :8000 and the UI on :8080. The API container
trains v1 on first start if its volume is empty.

### Roles

| Role | Can |
|---|---|
| viewer | dashboards, analytics, history, data check, models, research evidence, PDF reports |
| officer | viewer + predict, what-if, batch upload, record outcomes |
| admin | officer + retrain / activate (rollback) models, settings, users, audit log |

## API

All endpoints are under `/api`. Errors use one envelope: `{"error": {"code", "message", "details"}}`.

| Method & path | Role | Purpose |
|---|---|---|
| `POST /auth/login` (form) | public | JWT access token |
| `GET /auth/me`, `POST /auth/change-password` | any | current user, password change |
| `GET/POST /users`, `PATCH /users/{id}` | admin | user management |
| `GET /schema` | any | categories, feature ranges, actionable/immutable fields, defaults |
| `POST /predict` | officer | calibrated risk, tier, conformal label, SHAP factors, recourse plan, legacy-rule comparison, stability badge (stored) |
| `POST /predict/whatif` | officer | live risk for the simulator (not stored) |
| `GET /predictions`, `GET /predictions/{id}` | any | history (filters: tier, flagged, district, batch, outcome, search) |
| `GET /predictions/{id}/report.pdf` | any | per-project PDF (risk, factors, actions, effort, uncertainty, model version, data hash) |
| `POST /predictions/{id}/outcome` | officer | record the real outcome (feedback) |
| `POST /batch` (multipart CSV) | officer | validation report, scoring, PSI drift; advice computed in the background |
| `GET /batches`, `GET /batches/{id}`, `GET /batches/{id}/download` | any | batch status and scored CSV |
| `GET /drift` | any | PSI per uploaded batch |
| `POST /prioritise` | any | fix-first vs risk-only selection under capacity N (+ optional effort budget) |
| `GET /dashboard` | any | KPIs |
| `GET /analytics/rates` | any | delay rate by district and stage with n, Wilson 95% CIs and chi-square test |
| `GET /analytics/delay-by?field=` | any | rate table for one categorical field |
| `GET /analytics/bottlenecks` | any | portfolio bottleneck analysis (from `results/`) |
| `GET /data/check` | any | counts, missing values, duplicates, logical violations, balance, stage warnings, data-origin note |
| `GET /models`, `GET /models/{v}` | any | versions, metrics, CV comparison, confusion matrix, reliability data |
| `GET /models/{v}/card.json`, `GET /models/{v}/card.md` | any | model card export |
| `POST /models/retrain`, `GET /models/jobs/{id}` | admin | retrain on dataset + usable feedback (background job) |
| `POST /models/{v}/activate` | admin | activate / roll back a version |
| `GET /feedback/summary` | any | feedback rows usable for retraining |
| `GET /audit` | admin | audit log |
| `GET/PUT /settings` | any / admin | default cost ratio, capacity, safety margin |
| `GET /research/summary`, `GET /research/figures/{name}` | any | research results for the Evidence page |
| `GET /research/official`, `GET /research/official/figures/{study}/{name}` | any | validation on the official MoSPI reports (paper Tables II and IX, each value with its source) |
| `GET /health` | public | liveness, active model version, dataset hash |

## Method in brief

- **Leakage-safe pipeline.** Every model is a `Pipeline(preprocessing, classifier)`, so scaling and one-hot
  encoding are refitted inside every fold. Stratified 60/20/20 train/validation/test split (seed 42). The
  decision threshold, risk tiers and conformal quantile are tuned on validation only; test is used once,
  for reporting.
- **Benchmark.** Ten models (majority, stage-only LR, LR, decision tree, random forest, gradient boosting,
  SVC, HistGB, LightGBM, XGBoost) under repeated stratified 5×3 CV, reporting AUC, PR-AUC, F1, F2, Brier
  and ECE. F1/F2 thresholds are tuned on an inner split of each training fold. The production model is the
  highest mean CV AUC; Nadeau-Bengio corrected t-tests compare it with the others.
- **Calibration and conformal.** Sigmoid vs isotonic is chosen by nested-CV Brier (cross-fitted,
  `ensemble=False`). Split conformal (LAC score, α = 0.10) is calibrated on validation.
- **Decision layer.** The officer's cost ratio (missed delay : false alarm) selects the expected-cost-minimising
  threshold on validation. Tiers: Low (validation delay rate ≤ 10%), Medium, High (≥ threshold) and
  Critical (validation delay rate ≥ 90%). Decision-curve analysis is in `results/decision_curve.csv`.
- **Recourse.** Actionable fields: acquired parcels (↑ to total), compensation pending, legal cases,
  documents pending, objections, approval days (↓ to 0), survey completion (↑ to 100). District, stage,
  total parcels, landowners and previous delay are never changed. Pending parcels and land-pending % are
  recomputed. The search is a grid over backlog fractions {0, .25, .5, .75, 1} followed by greedy
  tightening that minimises MAD-scaled (optionally weighted) L1 effort, subject to risk < threshold − margin.
- **Baselines.** Rule-minimum and rule-full (the previous system's 8 quartile rules), SHAP top-k (k = 1, 2, 3),
  nearest unlike neighbour, DiCE (random) and maximal action. Each is scored for validity, effort,
  plausibility, constraint violations and robustness under 10 bootstrap retrains plus LR and RF.
- **Fix-first.** Projects are ranked by model-estimated risk reduction per unit effort under a capacity N
  and an optional effort budget; neither budget is ever exceeded (tested).

## Reproducing the research

```bash
make research        # = python -m research.run_all (per-step runtimes: results/run_manifest.json)
make figures         # rebuild figures/tables/summary from existing results only
```

Outputs:

- `results/*.json|csv`: one set per experiment (benchmark, calibration, conformal, decision,
  monotone, advice audit and sensitivities, fix-first, stability, LODO, learning curve, ablations, bottlenecks);
- `figures/*.png|pdf`: AUC benchmark, calibration curve, conformal coverage, decision curve, tier delay
  rate, advice validity/effort, risk vs effort, robustness, stability, SHAP summary, fix-first curves,
  learning curve, LODO;
- `results/tables.tex`: IEEE-style tables (plain `\hline`, no extra packages);
- `results/summary.md|csv`: every metric with its source file;
- `results/run_manifest.json`: seed, dataset SHA-256, library versions, per-step runtimes.

The saved CV benchmark and production bundle are reused only if the dataset hash and seed match.
To start from scratch, delete `results/` (or run `make clean-results`).

## Validation on official MoSPI reports

The prediction layer (pipeline, CV model selection, calibration, cost-tuned threshold, conformal sets)
is also re-fitted and tested on two official Flash Reports of MoSPI on central-sector infrastructure
projects of Rs 150 crore and above: June 2024 and October 2026 (PAIMANA). The project lists are extracted
from the published PDFs in `Data/mospi/` and checked against each report's own sector and state totals.
Only sanction-time fields are used as features. Recourse and fix-first are **not** run on these reports:
they contain no field an officer could change.

```bash
python -m research.mospi.run_all --study june2024   # June 2024 -> results/mospi, figures/mospi
python -m research.mospi.run_all --study all        # Oct 2026, Oct 2026 not yet due, June 2024 under the
                                                    # Oct 2026 label rule, comparison, paper tables
python -m research.mospi.run_all --study paper      # only rebuild the comparison and paper_tables.{json,md,tex}
python -m research.mospi.run_all --study oct2026_nyd --only-elapsed   # only the elapsed-time baselines
python -m research.run_all --mospi                  # main study, then all of the above
```

- `results/mospi/paper_tables.md` lists every number of the paper's official-data sections (Tables I and
  III and the in-text numbers) with its source file; `paper_tables.tex` has the two tables in LaTeX.
- `results/mospi/oct2026/comparison_with_june2024.md` puts the two reports side by side.
- `elapsed_baseline.json` (each study): the not-yet-due test projects ranked by the model and by two
  calendar-only scores (months since approval; share of the planned duration elapsed). On the October 2026
  not-yet-due projects the elapsed share matches the model, so the model's forward-looking skill beyond
  elapsed time is not shown.
- `results/mospi/june2024_unified_label/`: sensitivity analysis, June 2024 labelled with the October 2026
  rule (`max(expected, report month)`), so both editions use one label definition. The June 2024 results in
  `results/mospi/` are unchanged.
- `python -m research.check_consistency` also runs the MoSPI checks (`research.mospi.check`,
  `research.mospi.check_oct2026`) when those studies have been run.

Labels are the schedule status printed at the report date, not final outcomes, and past-deadline projects
are almost always delayed. So the deadline-only rule and the *not yet due* study are the honest yardsticks.
These models are separate from the production land-acquisition model; the app shows them read-only
on the *Research evidence* page.

## Tests

```bash
make test   # = python -m pytest
```

The tests cover:
- recourse: immutables untouched, feasible directions, derived identities, validity, MAD effort, per-feature minimality, margin;
- preprocessing leakage: scaler fitted on the training fold only, threshold tuned on validation;
- monotone constraints respected;
- conformal coverage on held-out data;
- calibration: bounds and method selection;
- fix-first: budgets never exceeded, ordering;
- API: auth, roles, validation envelope, every endpoint group, retrain and rollback;
- MoSPI reports: PDF parsing, extraction against the reports' own totals, target and leakage rules,
  the unified-label and elapsed-time sensitivity analyses, paper tables re-rendered from source
  (`tests/test_mospi*.py`; PDF tests skip if the PDFs are absent).

The API tests train a fast logistic-regression model into a temporary directory
(`TRAIN_MODEL_OVERRIDE=lr`), so they do not depend on `make train`.

## Limitations

- See the auto-generated *Dataset limitations* above (district signal, rare stages).
- Hyper-parameters are fixed, sensible defaults (listed in each model card); there is no nested tuning.
- Recourse validity is judged by the same family of models that produced the risk. The robustness and
  stability analyses quantify how fragile that is, but they cannot replace real follow-up outcomes.
- The effort scale (MAD-scaled L1) treats one typical spread of each field as equal effort. It is a modelling
  assumption; `results/advice_cost_sensitivity.json` shows how strongly the advice depends on it.
- The default cost ratio (2:1) is a policy assumption, configurable per officer and in Settings.
- Drift warnings use PSI against the training split; PSI is noisy for batches under ~100 rows.
- Windows note: on machines with Application Control, freshly downloaded native modules can be blocked.
  The frontend uses rollup's WebAssembly build (`overrides` in `frontend/package.json`) for this reason.
