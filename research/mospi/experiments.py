"""Steps 3-5: profile, CV benchmark, held-out evaluation, calibration, threshold, conformal,
leave-one-sector-out, SHAP, risk ranking, regression check and the status-aware variant.

Reuses the core library: model zoo (``make_classifier``), metrics, Nadeau-Bengio test,
the repeated stratified 5x3 folds, cost-sensitive threshold, split / Mondrian conformal
and the percentile bootstrap (seed 42, 1,000 resamples). Preprocessing lives inside each
Pipeline; calibration method is chosen on the training split (out-of-fold Brier); threshold and conformal quantiles use validation only;
the test split is scored once.

The recourse / advice method is NOT run on this data: the report has no actionable
fields (only sanction-time descriptors and status-as-of-report-date fields).

The active study (``common.use``) selects the dataset module ``D`` and the output folder;
study-specific wording (target definition, label date) comes from that dataset module.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from scipy import stats as st
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score)
from sklearn.model_selection import RepeatedKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from bhoomiguard import config as C
from bhoomiguard.benchmark import METRICS, cv_folds
from bhoomiguard.calibration import oof_predictions
from bhoomiguard.conformal import MondrianConformal, SplitConformal
from bhoomiguard.decision import COST_RATIO_GRID, cost_threshold, expected_cost
from bhoomiguard.explain import TREE_TYPES, base_pipeline
from bhoomiguard.metrics import at_threshold, best_fbeta_threshold, ece, reliability_table, threshold_free
from bhoomiguard.models import MODEL_LABELS, NamedMonotoneLGBM, make_classifier
from bhoomiguard.stats import nadeau_bengio, rate_table, wilson_ci

from ..bootstrap import N_RESAMPLES, bootstrap, interval, resample_indices
from . import common
from .common import SEED, load_json, save_csv, save_json
from .parse import months_between


class _ActiveDataset:
    """Forwards attribute access to the dataset module of the active study."""
    def __getattr__(self, name):
        return getattr(common.dataset(), name)


D = _ActiveDataset()

log = logging.getLogger("research.mospi")
MODELS = ["majority", "lr", "rf", "gb", "hgb", "lgbm", "xgb"]
MIN_CATEGORY_FREQ = 5          # rarer agency/state/sector levels pooled into one 'infrequent' column
LOSO_MIN_N = 30                # leave-one-sector-out: sectors with >= 30 projects ...
LOSO_MIN_CLASS = 5             # ... and >= 5 of each class
TOP_FRACTIONS = [0.05, 0.10, 0.20, 0.30, 0.50]
TOP_N = [10, 25, 50, 100]
ALPHA = C.CONFORMAL_ALPHA
COST_RATIO = C.DEFAULT_COST_RATIO


def recourse_statement() -> str:
    return ("The recourse / 'what to fix' advice method was not run on the MoSPI data: the report "
            "contains no actionable project fields, only sanction-time descriptors (agency, sector, "
            f"state, cost, dates) and status fields reported as of {D.STATUS_DATE_TEXT}.")


# ---------------------------------------------------------------- pipelines
def make_prep(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    t = []
    if numeric:
        t.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), numeric))
    if categorical:
        t.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_CATEGORY_FREQ,
                                       sparse_output=False), categorical))
    return ColumnTransformer(t, remainder="drop", verbose_feature_names_out=True).set_output(transform="pandas")


def make_model(name: str, feats: list[str], seed: int = SEED) -> Pipeline:
    numeric = [f for f in feats if f in D.NUMERIC + D.STATUS_NUMERIC]
    categorical = [f for f in feats if f in D.CATEGORICAL]
    return Pipeline([("prep", make_prep(numeric, categorical)), ("clf", make_classifier(name, seed, n_jobs=1))])


def make_calibrated(name: str, feats: list[str], method: str, seed: int = SEED) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(make_model(name, feats, seed), method=method,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=seed), ensemble=False)


def original_feature(col: str) -> str:
    prefix, _, rest = col.partition("__")
    if prefix == "num":
        return rest
    for c in D.CATEGORICAL:
        if rest.startswith(c + "_"):
            return c
    raise KeyError(col)


def split(y: np.ndarray, seed: int = SEED):
    """Stratified 60/20/20 train/validation/test indices (same proportions and seed as the main study)."""
    idx = np.arange(len(y))
    tr_f, va_f, te_f = C.SPLIT
    tr, rest = train_test_split(idx, test_size=va_f + te_f, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=te_f / (va_f + te_f), stratify=y[rest], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)


# ---------------------------------------------------------------- profile
def state_label_counts(state: pd.Series) -> dict:
    """Distinct state labels of all listed projects, split into single-place labels (a state or UT,
    PAN India, offshore) and multi-state labels (June 2024 prints one 'MULTI STATE' label, October 2026
    one 'Multi-States (...)' label per combination of states)."""
    lab = state.dropna().astype(str)
    multi = lab.str.upper().str.startswith("MULTI")
    single = lab[~multi]
    other = single.str.upper().str.contains("PAN INDIA|OFFSHORE")
    return {"labels": int(lab.nunique()), "single_place_labels": int(single.nunique()),
            "states_and_uts": int(single[~other].nunique()), "pan_india_or_offshore_labels": int(single[other].nunique()),
            "multi_state_labels": int(lab[multi].nunique()), "multi_state_projects": int(multi.sum())}


def profile(df_all: pd.DataFrame) -> dict:
    m = D.modelling_frame(df_all)
    y = D.target(m)
    k, n = int(y.sum()), len(y)
    lo, hi = wilson_ci(k, n)
    ov = m["time_overrun_months"]
    out = {
        "n_projects_extracted": int(len(df_all)),
        "n_with_target": n,
        "n_excluded_no_target": int(len(df_all) - n),
        **D.exclusion_counts(df_all),
        "target_definition": D.TARGET_DEFINITION,
        "label_date": D.LABEL_DATE,
        "n_delayed": k, "n_not_delayed": n - k,
        "delay_rate": k / n, "delay_rate_wilson_ci": {"ci_low": lo, "ci_high": hi},
        "delay_rate_bootstrap": bootstrap(lambda i: float(y[i].mean()), n),
        "n_overrun_negative": int((ov < 0).sum()), "n_overrun_zero": int((ov == 0).sum()),
        "overrun_months": {"mean": float(ov.mean()), "median": float(ov.median()), "std": float(ov.std()),
                           "q25": float(ov.quantile(.25)), "q75": float(ov.quantile(.75)),
                           "min": float(ov.min()), "max": float(ov.max())},
        "overrun_months_delayed_only": {"mean": float(ov[y == 1].mean()), "median": float(ov[y == 1].median())},
        "n_sectors": int(m.sector.nunique()), "n_states": int(m.state.nunique()), "n_agencies": int(m.agency.nunique()),
        "state_labels_listed": state_label_counts(df_all["state"]),
        "n_north_east": int(m.is_north_east.sum()),
        "features_sanction": D.SANCTION_FEATURES, "features_status_aware": D.STATUS_AWARE_FEATURES,
        "forbidden_features": sorted(D.FORBIDDEN),
        "feature_missing": {c: int(m[c].isna().sum()) for c in D.STATUS_AWARE_FEATURES},
        "min_category_frequency": MIN_CATEGORY_FREQ,
        "recourse": {"run": False, "reason": recourse_statement()},
        **D.profile_extra(df_all, m),
    }
    save_json("dataset_profile.json", out)
    save_csv("sector_rates.csv", pd.DataFrame(rate_table(m, "sector", y)))
    save_csv("state_rates.csv", pd.DataFrame(rate_table(m, "state", y)))
    return out


# ---------------------------------------------------------------- CV benchmark
def _fold(name, fold, X, y, tr, te, feats, seed):
    inner_tr, inner_va = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=seed + fold)
    model = make_model(name, feats, seed)
    t0 = time.perf_counter()
    model.fit(X.iloc[inner_tr], y[inner_tr])
    fit_s = time.perf_counter() - t0
    p_va = model.predict_proba(X.iloc[inner_va])[:, 1]
    p_te = model.predict_proba(X.iloc[te])[:, 1]
    rec = {"model": name, "fold": fold, "n_train": int(len(tr)), "n_test": int(len(te)), "fit_seconds": fit_s}
    rec.update(threshold_free(y[te], p_te))
    rec["f1"] = at_threshold(y[te], p_te, best_fbeta_threshold(y[inner_va], p_va, 1.0))["f1"]
    rec["f2"] = at_threshold(y[te], p_te, best_fbeta_threshold(y[inner_va], p_va, 2.0))["f2"]
    return rec


def cv_benchmark(m: pd.DataFrame, feats: list[str], tag: str, status_aware: bool = False) -> dict:
    X = D.features(m, feats, status_aware=status_aware)
    y = D.target(m)
    folds = cv_folds(y, SEED)
    recs = Parallel(n_jobs=-1)(delayed(_fold)(nm, i, X, y, tr, te, feats, SEED)
                               for nm in MODELS for i, (tr, te) in enumerate(folds))
    pf = pd.DataFrame(recs)
    agg = pf.groupby("model")[METRICS + ["fit_seconds"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg["label"] = agg["model"].map(MODEL_LABELS)
    agg = agg.sort_values("auc_mean", ascending=False).reset_index(drop=True)
    ranked = [r for r in agg["model"] if r != "majority"]
    top, second = ranked[0], ranked[1]
    n_tr, n_te = int(pf.n_train.iloc[0]), int(pf.n_test.iloc[0])

    def nb(a, b, metric):
        da = pf[pf.model == a].sort_values("fold")[metric].to_numpy()
        db = pf[pf.model == b].sort_values("fold")[metric].to_numpy()
        return {"reference": a, "other": b, "metric": metric, **nadeau_bengio(da - db, n_tr, n_te)}
    top_two = [nb(top, second, mt) for mt in METRICS]
    vs_all = [nb(top, o, mt) for o in MODELS if o != top for mt in ("auc", "brier")]
    save_csv(f"cv_{tag}_folds.csv", pf)
    save_csv(f"cv_{tag}_summary.csv", agg)
    save_csv(f"cv_{tag}_nadeau_bengio.csv", pd.DataFrame(top_two + vs_all))
    out = {"features": feats, "status_aware": status_aware, "n": int(len(y)), "seed": SEED,
           "n_splits": C.CV_FOLDS, "n_repeats": C.CV_REPEATS,
           "selection_rule": "highest mean ROC-AUC over repeated stratified 5x3 CV (majority baseline excluded)",
           "selected_model": top, "second_model": second,
           "summary": agg.to_dict(orient="records"), "nadeau_bengio_top_two": top_two,
           "nadeau_bengio_top_vs_all": vs_all}
    save_json(f"cv_{tag}.json", out)
    return out


# ---------------------------------------------------------------- held-out evaluation
def _metric_cis(y: np.ndarray, p: np.ndarray, t: float, idx: np.ndarray) -> dict:
    def tf(key):
        return lambda i: threshold_free(y[i], p[i])[key]
    out = {k: bootstrap(tf(k), len(y), idx=idx) for k in ("auc", "pr_auc", "brier", "ece")}
    for k in ("f1", "f2", "precision", "recall", "specificity", "accuracy", "flag_rate"):
        out[k] = bootstrap(lambda i, k=k: at_threshold(y[i], p[i], t)[k], len(y), idx=idx)
    out["expected_cost"] = bootstrap(lambda i: expected_cost(y[i], p[i], t, COST_RATIO), len(y), idx=idx)
    return out


def _conformal_cis(cp, p: np.ndarray, y: np.ndarray, idx: np.ndarray) -> dict:
    keys = ("coverage", "coverage_delayed", "coverage_not_delayed", "mean_set_size", "share_singleton",
            "share_uncertain_both")
    base = cp.evaluate(p, y)
    out = {"point": base}
    for k in keys:
        samples = []
        for r in idx:
            v = cp.evaluate(p[r], y[r])[k]
            samples.append(np.nan if v is None else v)
        out[k] = interval(base[k], np.array(samples))
    return out


def _capture(y: np.ndarray, p: np.ndarray, k: int) -> tuple[float, float]:
    order = np.argsort(-p, kind="stable")[:k]
    return float(y[order].sum() / max(y.sum(), 1)), float(y[order].mean())


def ranking(y: np.ndarray, p: np.ndarray, idx: np.ndarray) -> dict:
    n = len(y)
    rows = []
    specs = [("fraction", f, max(1, int(round(f * n)))) for f in TOP_FRACTIONS] + [("count", k, k) for k in TOP_N if k <= n]
    for kind, val, k in specs:
        cap, prec = _capture(y, p, k)
        frac = k / n
        cap_ci = bootstrap(lambda i: _capture(y[i], p[i], k)[0], n, idx=idx)
        prec_ci = bootstrap(lambda i: _capture(y[i], p[i], k)[1], n, idx=idx)
        rows.append({"kind": kind, "value": val, "top_n": k, "share_of_delayed_captured": cap,
                     "random_expected_share": frac, "lift_vs_random": cap / frac,
                     "precision_at_n": prec, "base_rate": float(y.mean()),
                     "captured_ci": cap_ci, "precision_ci": prec_ci})
    curve = pd.DataFrame({"top_n": np.arange(1, n + 1)})
    order = np.argsort(-p, kind="stable")
    curve["share_captured_model"] = np.cumsum(y[order]) / y.sum()
    curve["share_captured_random"] = curve["top_n"] / n
    curve["share_captured_oracle"] = np.minimum(curve["top_n"], y.sum()) / y.sum()
    save_csv("ranking_curve.csv", curve)
    return {"n_test": n, "n_delayed_test": int(y.sum()), "rows": rows}


def heldout(m: pd.DataFrame, cv: dict) -> dict:
    feats = D.SANCTION_FEATURES
    name = cv["selected_model"]
    X = D.features(m, feats)
    y = D.target(m)
    tr, va, te = split(y)
    Xtr, Xva, Xte = X.iloc[tr], X.iloc[va], X.iloc[te]
    ytr, yva, yte = y[tr], y[va], y[te]

    models = {"uncalibrated": make_model(name, feats).fit(Xtr, ytr)}
    for meth in ("sigmoid", "isotonic"):
        models[meth] = make_calibrated(name, feats, meth).fit(Xtr, ytr)
    pv = {k: mdl.predict_proba(Xva)[:, 1] for k, mdl in models.items()}
    pt = {k: mdl.predict_proba(Xte)[:, 1] for k, mdl in models.items()}
    # The calibration method is chosen on the training split only (5-fold out-of-fold Brier, as in the
    # synthetic study), so the validation split, which calibrates the conformal quantile and the
    # threshold, plays no part in choosing the score function.
    oof = {k: threshold_free(ytr, oof_predictions(make_calibrated(name, feats, k), Xtr, ytr, SEED, n_jobs=1))
           for k in ("sigmoid", "isotonic")}
    chosen = min(("sigmoid", "isotonic"), key=lambda k: oof[k]["brier"])
    calib = {"rule": "lower 5-fold out-of-fold Brier on the training split, sigmoid vs isotonic "
                     "(each 5-fold cross-fitted on its training folds, ensemble=False); validation not used",
             "chosen": chosen, "train_oof": oof,
             "validation": {k: threshold_free(yva, v) for k, v in pv.items()},
             "test": {k: threshold_free(yte, v) for k, v in pt.items()}}
    idx = resample_indices(len(yte), N_RESAMPLES, SEED)
    calib["test_ci"] = {k: {mt: bootstrap(lambda i, v=v, mt=mt: threshold_free(yte[i], v[i])[mt], len(yte), idx=idx)
                            for mt in ("brier", "ece")} for k, v in pt.items()}
    save_json("calibration.json", calib)
    rel = []
    for k in ("uncalibrated", chosen):
        for r in reliability_table(yte, pt[k]):
            rel.append({"model": k, **r})
    save_csv("reliability_test.csv", pd.DataFrame(rel))

    p_va, p_te = pv[chosen], pt[chosen]
    thr = {str(r): cost_threshold(yva, p_va, r) for r in COST_RATIO_GRID}
    t = thr[str(COST_RATIO)]["threshold"]
    t_f1 = best_fbeta_threshold(yva, p_va, 1.0)
    rows = []
    for r in COST_RATIO_GRID:
        tt = thr[str(r)]["threshold"]
        rows.append({"cost_ratio": r, "threshold": tt, **{f"test_{k}": v for k, v in at_threshold(yte, p_te, tt).items()
                                                         if k != "threshold"},
                     "test_expected_cost": expected_cost(yte, p_te, tt, r)})
    save_csv("threshold_by_cost_ratio.csv", pd.DataFrame(rows))

    test = {"model": name, "calibration": chosen, "n_train": int(len(tr)), "n_val": int(len(va)),
            "n_test": int(len(te)), "test_delay_rate": float(yte.mean()),
            "cost_ratio": COST_RATIO, "threshold": t, "threshold_rule": thr[str(COST_RATIO)],
            "f1_threshold_validation": t_f1,
            "at_threshold": at_threshold(yte, p_te, t), "at_f1_threshold": at_threshold(yte, p_te, t_f1),
            **threshold_free(yte, p_te)}
    test["ci"] = _metric_cis(yte, p_te, t, idx)
    test["ci_at_f1_threshold"] = {"f1": bootstrap(lambda i: at_threshold(yte[i], p_te[i], t_f1)["f1"], len(yte), idx=idx)}
    # majority-class baseline on the same test split (prior from train)
    p_base = np.full(len(yte), ytr.mean())
    test["majority_baseline"] = {"brier": float(threshold_free(yte, p_base)["brier"]),
                                 "brier_ci": bootstrap(lambda i: threshold_free(yte[i], p_base[i])["brier"], len(yte), idx=idx)}
    save_json("test_metrics.json", test)

    sc = SplitConformal.fit(p_va, yva, ALPHA)
    mc = MondrianConformal.fit(p_va, yva, ALPHA)
    conf = {"alpha": ALPHA, "calibration_set": "validation split", "n_calibration": int(len(va)),
            "split": {"fit": sc.to_dict(), **_conformal_cis(sc, p_te, yte, idx)},
            "mondrian": {"fit": mc.to_dict(), **_conformal_cis(mc, p_te, yte, idx)}}
    save_json("conformal.json", conf)

    save_json("ranking.json", ranking(yte, p_te, idx))
    pred = pd.DataFrame({"row": te, "project_id": m["project_id"].to_numpy()[te], "sector": m["sector"].to_numpy()[te],
                         "y": yte, **{f"p_{k}": v for k, v in pt.items()},
                         "conformal_split": sc.labels(p_te), "conformal_mondrian": mc.labels(p_te)})
    save_csv("test_predictions.csv", pred)
    return {"models": models, "chosen": chosen, "Xtr": Xtr, "Xte": Xte, "yte": yte, "name": name}


# ---------------------------------------------------------------- leave-one-sector-out
def _loso_one(sector, name, feats, X, y, sec):
    hold = sec == sector
    mdl = make_model(name, feats).fit(X[~hold], y[~hold])
    p = mdl.predict_proba(X[hold])[:, 1]
    yy = y[hold]
    return sector, yy, p


def loso(m: pd.DataFrame, cv: dict) -> dict:
    feats = D.SANCTION_FEATURES
    name = cv["selected_model"]
    X = D.features(m, feats)
    y = D.target(m)
    sec = m["sector"].to_numpy()
    counts = m.groupby("sector")["delayed"].agg(["size", "sum"])
    eligible = [s for s, r in counts.iterrows()
                if r["size"] >= LOSO_MIN_N and r["sum"] >= LOSO_MIN_CLASS and r["size"] - r["sum"] >= LOSO_MIN_CLASS]
    res = Parallel(n_jobs=-1)(delayed(_loso_one)(s, name, feats, X, y, sec) for s in eligible)
    rows = []
    for s, yy, p in res:
        ci = bootstrap(lambda i: float(roc_auc_score(yy[i], p[i])) if 0 < yy[i].sum() < len(i) else np.nan, len(yy))
        rows.append({"sector": s, "n": int(len(yy)), "delay_rate": float(yy.mean()), "auc": float(roc_auc_score(yy, p)),
                     "auc_ci_low": ci["ci_low"], "auc_ci_high": ci["ci_high"],
                     "brier": float(threshold_free(yy, p)["brier"]), "auc_ci": ci})
    df = pd.DataFrame(rows).sort_values("n", ascending=False)
    save_csv("loso.csv", df.drop(columns=["auc_ci"]))
    w = df["n"] / df["n"].sum()
    out = {"model": name, "rule": f"sectors with >= {LOSO_MIN_N} projects and >= {LOSO_MIN_CLASS} of each class; "
                                 "train on all other sectors (uncalibrated pipeline), score the held-out sector",
           "n_sectors_evaluated": int(len(df)), "sectors_excluded": sorted(set(counts.index) - set(eligible)),
           "weighted_mean_auc": float((w * df["auc"]).sum()), "min_auc": float(df["auc"].min()),
           "max_auc": float(df["auc"].max()), "per_sector": df.to_dict(orient="records")}
    save_json("loso.json", out)
    return out


# ---------------------------------------------------------------- SHAP
def shap_summary(h: dict) -> dict:
    model = h["models"][h["chosen"]]
    pipe = base_pipeline(model)
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    inner = clf.model_ if isinstance(clf, NamedMonotoneLGBM) else clf
    zb, zt = prep.transform(h["Xtr"]), prep.transform(h["Xte"])
    if isinstance(inner, LogisticRegression):
        exp = shap.LinearExplainer(inner, shap.maskers.Independent(zb, max_samples=len(zb)))
        kind = "linear"
    elif isinstance(inner, TREE_TYPES) or type(inner).__name__ in ("LGBMClassifier", "XGBClassifier"):
        exp = shap.TreeExplainer(inner, feature_perturbation="tree_path_dependent")
        kind = "tree"
    else:
        raise RuntimeError(f"no SHAP explainer for {type(inner).__name__}")
    vals = exp.shap_values(zt)
    if isinstance(vals, list):
        vals = vals[1]
    vals = np.asarray(vals)
    if vals.ndim == 3:
        vals = vals[:, :, 1]
    cols = list(zt.columns)
    raw = pd.DataFrame(vals, columns=cols)
    groups = [original_feature(c) for c in cols]
    grouped = raw.T.groupby(groups, sort=False).sum().T[D.SANCTION_FEATURES]
    save_csv("shap_values_test.csv", grouped)
    imp = grouped.abs().mean().sort_values(ascending=False)
    rows = []
    for rank, (f, v) in enumerate(imp.items(), start=1):
        rec = {"rank": rank, "feature": f, "label": D.LABELS[f], "mean_abs_shap": float(v)}
        if f in D.NUMERIC:
            rho = st.spearmanr(h["Xte"][f].to_numpy(), grouped[f].to_numpy()).statistic
            rec["spearman_value_vs_shap"] = float(rho)
        rows.append(rec)
    save_csv("shap_importance.csv", pd.DataFrame(rows))
    col_imp = raw.abs().mean().sort_values(ascending=False)
    top_cols = pd.DataFrame({"column": col_imp.index[:15], "mean_abs_shap": col_imp.values[:15]})
    save_csv("shap_top_columns.csv", top_cols)
    out = {"model": h["name"], "explainer": kind, "scale": "log-odds margin of the base model inside the calibrated "
           "wrapper (calibration is monotone in the margin)", "n_test": int(len(zt)), "importance": rows,
           "top_one_hot_columns": top_cols.to_dict(orient="records")}
    save_json("shap.json", out)
    # one-hot level SHAP matrix and features, kept only for the beeswarm figure
    raw.to_csv(_shap_raw_path(), index=False)
    zt.to_csv(_shap_raw_path("features"), index=False)
    return out


def _shap_raw_path(kind: str = "values"):
    return common.results_dir() / f"shap_test_{kind}_onehot.csv"


# ---------------------------------------------------------------- regression check
def regression_check(m: pd.DataFrame) -> dict:
    feats = D.SANCTION_FEATURES
    X = D.features(m, feats)
    y = m["time_overrun_months"].to_numpy(dtype=float)
    numeric = [f for f in feats if f in D.NUMERIC]
    cat = [f for f in feats if f in D.CATEGORICAL]
    regs = {"mean": DummyRegressor(), "ridge": Ridge(alpha=1.0),
            "hgb": HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                                 min_samples_leaf=40, random_state=SEED)}
    rkf = RepeatedKFold(n_splits=C.CV_FOLDS, n_repeats=C.CV_REPEATS, random_state=SEED)
    recs = []
    for nm, reg in regs.items():
        for i, (tr, te) in enumerate(rkf.split(X)):
            mdl = Pipeline([("prep", make_prep(numeric, cat)), ("reg", clone(reg))]).fit(X.iloc[tr], y[tr])
            pr = mdl.predict(X.iloc[te])
            recs.append({"model": nm, "fold": i, "mae": mean_absolute_error(y[te], pr),
                         "rmse": float(np.sqrt(mean_squared_error(y[te], pr))), "r2": r2_score(y[te], pr),
                         "spearman": float(st.spearmanr(y[te], pr).statistic) if nm != "mean" else np.nan})
    pf = pd.DataFrame(recs)
    save_csv("regression_cv_folds.csv", pf)
    agg = pf.groupby("model")[["mae", "rmse", "r2", "spearman"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index().sort_values("mae_mean")
    save_csv("regression_cv_summary.csv", agg)
    best = str(agg[agg.model != "mean"].iloc[0]["model"])
    yb = D.target(m)
    tr, va, te = split(yb)
    trv = np.concatenate([tr, va])
    mdl = Pipeline([("prep", make_prep(numeric, cat)), ("reg", clone(regs[best]))]).fit(X.iloc[trv], y[trv])
    pr = mdl.predict(X.iloc[te])
    base = np.full(len(te), y[trv].mean())
    yt = y[te]
    out = {"target": "time_overrun_months", "features": feats, "cv": agg.to_dict(orient="records"),
           "best_by_cv_mae": best, "test_fit_on": "train+validation (no tuning)",
           "test": {"mae": bootstrap(lambda i: mean_absolute_error(yt[i], pr[i]), len(yt)),
                    "r2": bootstrap(lambda i: r2_score(yt[i], pr[i]), len(yt)),
                    "spearman": bootstrap(lambda i: float(st.spearmanr(yt[i], pr[i]).statistic), len(yt)),
                    "mae_mean_baseline": bootstrap(lambda i: mean_absolute_error(yt[i], base[i]), len(yt))}}
    save_json("regression.json", out)
    return out


# ---------------------------------------------------------------- snapshot check
def snapshot_check(m: pd.DataFrame, cv: dict) -> dict:
    """How much of the label is explained by 'original completion date already passed at the report date'.

    The report lists only projects still ongoing at the report date, so a project whose
    original completion month has passed is delayed unless its expected date was not moved.
    """
    y = D.target(m)
    due = m["due_by_report_date"].astype(bool).to_numpy()
    groups = []
    for g, mask in (("due_by_report_date", due), ("not_yet_due", ~due)):
        k, n = int(y[mask].sum()), int(mask.sum())
        if n == 0:                     # e.g. a study restricted to not-yet-due projects
            continue
        lo, hi = wilson_ci(k, n)
        groups.append({"group": g, "n": n, "delayed": k, "delay_rate": k / n, "ci_low": lo, "ci_high": hi})
    tr, va, te = split(y)
    yt, rule = y[te], due[te].astype(float)
    pred = pd.read_csv(_results("test_predictions.csv"))
    calib = load_json("calibration.json")["chosen"]
    p = pred[f"p_{calib}"].to_numpy()
    dt = due[te]
    sub = {}
    for g, mask in (("due_by_report_date", dt), ("not_yet_due", ~dt)):
        yy, pp = yt[mask], p[mask]
        if len(np.unique(yy)) < 2:     # AUC undefined (empty group or one class only)
            sub[g] = {"n": int(mask.sum()), "delayed": int(yy.sum()), "auc": None,
                      "note": "AUC undefined: fewer than two classes in this group"}
            continue
        sub[g] = {"n": int(mask.sum()), "delayed": int(yy.sum()),
                  "auc": bootstrap(lambda i: float(roc_auc_score(yy[i], pp[i])) if 0 < yy[i].sum() < len(i) else np.nan,
                                   len(yy))}
    # 5x3 CV of the selected model inside each subgroup
    name = cv["selected_model"]
    cvsub = {}
    for g, mask in (("due_by_report_date", due), ("not_yet_due", ~due)):
        mm = m[mask].reset_index(drop=True)
        X, yy = D.features(mm, D.SANCTION_FEATURES), D.target(mm)
        if len(yy) == 0 or min(int(yy.sum()), int(len(yy) - yy.sum())) < C.CV_FOLDS:
            cvsub[g] = {"note": f"CV skipped: n={len(yy)}, delayed={int(yy.sum())} "
                                f"(each class needs >= {C.CV_FOLDS} rows)"}
            continue
        recs = Parallel(n_jobs=-1)(delayed(_fold)(nm, i, X, yy, a, b, D.SANCTION_FEATURES, SEED)
                                   for nm in ("majority", name) for i, (a, b) in enumerate(cv_folds(yy, SEED)))
        pf = pd.DataFrame(recs)
        cvsub[g] = {nm: {"auc_mean": float(d.auc.mean()), "auc_std": float(d.auc.std()),
                         "brier_mean": float(d.brier.mean())} for nm, d in pf.groupby("model")}
    # Paired comparison with the deadline-only rule: both AUCs on the same bootstrap resample of the
    # test split, so the interval of the difference accounts for their correlation (marginal CIs that
    # overlap do not by themselves show that the difference is not significant).
    if 0 < rule.sum() < len(rule):
        def _diff(i):
            if not 0 < yt[i].sum() < len(i):
                return np.nan
            return float(roc_auc_score(yt[i], p[i]) - roc_auc_score(yt[i], rule[i]))
        paired = {"model_auc_test": bootstrap(lambda i: float(roc_auc_score(yt[i], p[i])), len(yt)),
                  "model_minus_rule_auc_test": bootstrap(_diff, len(yt)),
                  "probability": f"p_{calib}"}
    else:
        paired = {"note": "rule is constant on the test split (no past-deadline project): comparison undefined"}
    out = {"report_month": D.REPORT_MONTH,
           "definition": "due_by_report_date = original_completion <= report month (diagnostic only, not a feature)",
           "groups": groups,
           "rule_auc_test": bootstrap(lambda i: float(roc_auc_score(yt[i], rule[i])), len(yt)),
           "model_vs_rule_paired": paired,
           "rule_auc_all_rows": float(roc_auc_score(y, due.astype(float))),
           "model": name, "model_auc_test_by_group": sub, "cv_within_group": cvsub}
    save_csv("snapshot_groups.csv", pd.DataFrame(groups))
    save_json("snapshot_check.json", out)
    return out


def _results(name: str):
    return common.results_dir() / name


# ---------------------------------------------------------------- elapsed-time baselines
#: Calendar-only scores. Neither is a model feature; both use only the approval month, the original
#: completion month and the report month, which are known without looking at the label.
ELAPSED_BASELINES = {
    "elapsed_months": "months from the approval month to the report month",
    "elapsed_share": "months from approval to the report month / planned duration (approval to original completion)",
}


def elapsed_scores(m: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per project: months since approval at the report date and the share of the planned duration
    elapsed (NaN where the approval month is missing or the planned duration is not positive)."""
    elapsed = np.array([np.nan if v is None else v for v in
                        (months_between(a, D.REPORT_MONTH) for a in m["date_of_approval"])], dtype=float)
    planned = m["planned_duration_months"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(planned > 0, elapsed / planned, np.nan)
    return {"elapsed_months": elapsed, "elapsed_share": share}


def capture_ties(y: np.ndarray, s: np.ndarray, k: int) -> float:
    """Share of the delayed projects among the ``k`` highest scores, with projects tied at the cut-off
    counted in proportion (the expected share under random tie-breaking; calendar scores and isotonic
    probabilities have many ties)."""
    if y.sum() == 0:
        return np.nan
    v = np.sort(s)[::-1][k - 1]
    above, at = s > v, s == v
    return float((y[above].sum() + (k - above.sum()) * y[at].mean()) / y.sum())


def elapsed_baseline(m: pd.DataFrame) -> dict:
    """Is the model more than a calendar? Elapsed-time baselines on the not-yet-due test projects.

    For projects whose original completion month lies after the report month the deadline-only rule is
    constant, but a project approved long ago has had longer to be rescheduled. Each baseline ranks
    projects by one calendar quantity (``ELAPSED_BASELINES``). Its only fitted parts use the training
    split: the median that fills a missing approval month, and the sign (more elapsed time = higher risk,
    unless the training-split AUC is below 0.5). The test projects, the model's probabilities and the
    bootstrap resamples (seed 42) are those of ``snapshot_check``, so the model's AUC here equals its
    not-yet-due AUC there, and every model-minus-baseline interval is paired.
    """
    y = D.target(m)
    due = m["due_by_report_date"].astype(bool).to_numpy()
    tr, va, te = split(y)
    pred = pd.read_csv(_results("test_predictions.csv"))
    if not np.array_equal(pred["row"].to_numpy(), te):
        raise RuntimeError("test_predictions.csv does not match the test split; rerun the study")
    calib = load_json("calibration.json")["chosen"]
    fit = tr[~due[tr]]                         # training projects not yet due
    sel = ~due[te]
    yt, p = y[te][sel], pred[f"p_{calib}"].to_numpy()[sel]
    n, k = int(len(yt)), max(1, int(round(0.10 * len(yt))))
    scores, info = {"model": p}, {}
    for name, s in elapsed_scores(m).items():
        missing = np.isnan(s)
        fill = float(np.nanmedian(s[fit]))
        s = np.where(missing, fill, s)
        auc_fit = float(roc_auc_score(y[fit], s[fit]))
        sign = 1.0 if auc_fit >= 0.5 else -1.0
        scores[name] = sign * s[te][sel]
        info[name] = {"definition": ELAPSED_BASELINES[name], "fill_value_train_median": fill,
                      "n_missing_train": int(missing[fit].sum()), "n_missing_test": int(missing[te][sel].sum()),
                      "sign": sign, "train_auc": auc_fit, "n_train": int(len(fit))}

    def ok(i):
        return 0 < yt[i].sum() < len(i)

    def auc(sc):
        return lambda i: float(roc_auc_score(yt[i], sc[i])) if ok(i) else np.nan

    res = {}
    for name, sc in scores.items():
        res[name] = {"auc": bootstrap(auc(sc), n),
                     "pr_auc": bootstrap(lambda i, sc=sc: float(average_precision_score(yt[i], sc[i])) if ok(i)
                                         else np.nan, n),
                     "top10_captured": bootstrap(lambda i, sc=sc: capture_ties(yt[i], sc[i], k), n)}
        if name != "model":
            res[name]["model_minus_baseline_auc"] = bootstrap(
                lambda i, sc=sc: float(roc_auc_score(yt[i], p[i]) - roc_auc_score(yt[i], sc[i])) if ok(i) else np.nan, n)
            res[name].update(info[name])
    out = {"report_month": D.REPORT_MONTH,
           "group": "not yet due at the report date (original completion after the report month), test split",
           "model": load_json("cv_sanction.json")["selected_model"], "probability": f"p_{calib}",
           "n_test": n, "n_delayed_test": int(yt.sum()), "top10_n": k,
           "random_top10_share": k / n if n else None,
           "direction_rule": "sign fixed on the training split's not-yet-due projects (AUC >= 0.5 -> more elapsed "
                             "time = higher risk); missing values filled with the training median",
           "results": res}
    save_json("elapsed_baseline.json", out)
    return out


# ---------------------------------------------------------------- status-aware variant
def status_aware(m: pd.DataFrame) -> dict:
    cv = cv_benchmark(m, D.STATUS_AWARE_FEATURES, "status_aware", status_aware=True)
    name = cv["selected_model"]
    X = D.features(m, D.STATUS_AWARE_FEATURES, status_aware=True)
    y = D.target(m)
    tr, va, te = split(y)
    mdl = make_model(name, D.STATUS_AWARE_FEATURES).fit(X.iloc[tr], y[tr])
    p = mdl.predict_proba(X.iloc[te])[:, 1]
    yt = y[te]
    out = {"label": "STATUS-AWARE VARIANT (uses expenditure share and physical progress as of "
                    f"{D.STATUS_DATE_TEXT}; not known at sanction)", "model": name, "features": D.STATUS_AWARE_FEATURES,
           "test_uncalibrated": {k: bootstrap(lambda i, k=k: threshold_free(yt[i], p[i])[k], len(yt))
                                 for k in ("auc", "pr_auc", "brier")}}
    save_json("status_aware.json", out)
    return out


# ---------------------------------------------------------------- candidate-pool check
#: Candidates of the synthetic benchmark that are not in the official-data pool ``MODELS``. Stage-only LR
#: has no counterpart (the reports have no stage field); these two could run but were not in the pool.
POOL_EXTRA = ["dt", "svc"]


def pool_check(m: pd.DataFrame) -> dict:
    """Would the synthetic benchmark's larger pool change the official-data model selection?

    Scores ``POOL_EXTRA`` on exactly the folds of ``cv_benchmark`` (same seed, inner splits and
    preprocessing), merges them with the saved ``cv_sanction`` fold results and reapplies the selection
    rule. Nothing downstream uses this file: the selected model, the test split and every reported
    metric still come from the seven-model pool.
    """
    cv = load_json("cv_sanction.json")
    feats = cv["features"]
    X = D.features(m, feats)
    y = D.target(m)
    folds = cv_folds(y, SEED)
    recs = Parallel(n_jobs=-1)(delayed(_fold)(nm, i, X, y, tr, te, feats, SEED)
                               for nm in POOL_EXTRA for i, (tr, te) in enumerate(folds))
    base = pd.read_csv(_results("cv_sanction_folds.csv"))
    pf = pd.concat([base, pd.DataFrame(recs)], ignore_index=True)
    agg = pf.groupby("model")["auc"].agg(["mean", "std"]).sort_values("mean", ascending=False)
    ranked = [r for r in agg.index if r != "majority"]
    top = cv["selected_model"]
    n_tr, n_te = int(pf.n_train.iloc[0]), int(pf.n_test.iloc[0])
    da = pf[pf.model == top].sort_values("fold")["auc"].to_numpy()
    tests = {}
    for o in POOL_EXTRA:
        db = pf[pf.model == o].sort_values("fold")["auc"].to_numpy()
        tests[o] = nadeau_bengio(da - db, n_tr, n_te)
    out = {"pool_reported": MODELS, "pool_extra": POOL_EXTRA,
           "not_applicable": {"stage_lr": "the reports have no project-stage field"},
           "selection_rule": cv["selection_rule"], "selected_model_reported": top,
           "selected_model_full_pool": ranked[0], "selection_unchanged": ranked[0] == top,
           "rank_of_extra": {o: ranked.index(o) + 1 for o in POOL_EXTRA}, "n_ranked": len(ranked),
           "cv_auc": {k: {"mean": float(r["mean"]), "std": float(r["std"])} for k, r in agg.iterrows()},
           "nadeau_bengio_selected_vs_extra_auc": tests}
    save_json("cv_sanction_pool_check.json", out)
    return out


def conformal_rank(n_cal: int, alpha: float) -> int:
    """Rank (1-based) of the calibration score that ``SplitConformal`` uses as its quantile.

    It applies ``np.quantile(scores, ceil((n_cal + 1)(1 - alpha)) / n_cal, method="higher")``; this
    mirrors that call on the ranks themselves, so the check follows the implementation exactly
    (the call selects one order statistic above ceil((n_cal + 1)(1 - alpha)) unless that is n_cal,
    which is slightly conservative and keeps coverage >= 1 - alpha).
    """
    level = np.ceil((n_cal + 1) * (1 - alpha)) / n_cal
    return int(np.quantile(np.arange(n_cal), level, method="higher")) + 1


def coverage_null(n_cal: int, alpha: float, n_test: int) -> np.ndarray:
    """Distribution of the number of covered test projects under exchangeability.

    If ``SplitConformal`` uses the r-th smallest of ``n_cal`` calibration scores (``conformal_rank``),
    then for exchangeable, almost surely distinct scores the coverage given the calibration set is
    Beta(r, n_cal + 1 - r), and the covered count on ``n_test`` new projects is beta-binomial
    (Vovk 2012; Angelopoulos and Bates 2023). Returns the probability mass function over 0..n_test.
    """
    r = conformal_rank(n_cal, alpha)
    return st.betabinom(n_test, r, n_cal + 1 - r).pmf(np.arange(n_test + 1))


def _null_summary(pmf: np.ndarray, covered: int) -> dict:
    n = len(pmf) - 1
    cdf = np.cumsum(pmf)
    lo = int(np.searchsorted(cdf, 0.025))
    hi = int(np.searchsorted(cdf, 0.975))
    return {"n_test": n, "covered": int(covered), "coverage": covered / n,
            "expected_coverage": float((np.arange(n + 1) * pmf).sum() / n),
            "range95_low": lo / n, "range95_high": hi / n,
            "p_at_most_observed": float(cdf[covered]),
            "p_at_least_observed": float(1.0 - (cdf[covered - 1] if covered > 0 else 0.0))}


def coverage_check() -> dict:
    """Finite-sample check of the saved conformal test coverage against what exchangeability implies.

    Uses only the saved ``conformal.json`` (calibration sizes, alpha, test coverages) and the class
    counts of ``test_predictions.csv``; it refits nothing. For split conformal the reference
    distribution is that of overall coverage; for Mondrian, that of each class and of their sum. A
    small ``p_at_most_observed`` says the test coverage is lower than exchangeability makes likely;
    a large one says the shortfall is consistent with it, which does not show that the target is met.
    """
    conf = load_json("conformal.json")
    y = pd.read_csv(common.results_dir() / "test_predictions.csv")["y"].to_numpy()
    n_cls = {"delayed": int((y == 1).sum()), "not_delayed": int((y == 0).sum())}
    alpha = conf["alpha"]

    def count(pt, key, n):
        return int(round(pt[key] * n))

    sp = conf["split"]
    n_cal = sp["fit"]["n_calibration"]
    split = {"n_calibration": n_cal, "rank": conformal_rank(n_cal, alpha),
             **_null_summary(coverage_null(n_cal, alpha, len(y)), count(sp["point"], "coverage", len(y)))}
    mo = conf["mondrian"]
    n_cal_c = {"delayed": mo["fit"]["n_calibration_delay"], "not_delayed": mo["fit"]["n_calibration_no_delay"]}
    pmfs, classes, total = {}, {}, 0
    for c in ("delayed", "not_delayed"):
        pmfs[c] = coverage_null(n_cal_c[c], alpha, n_cls[c])
        cov_c = count(mo["point"], f"coverage_{c}", n_cls[c])
        total += cov_c
        classes[c] = {"n_calibration": n_cal_c[c], "rank": conformal_rank(n_cal_c[c], alpha),
                      **_null_summary(pmfs[c], cov_c)}
    mondrian = {"classes": classes,
                "overall": _null_summary(np.convolve(pmfs["delayed"], pmfs["not_delayed"]), total)}
    out = {"alpha": alpha, "target_coverage": 1 - alpha,
           "assumption": "calibration (validation) and test projects exchangeable: random splits of one report",
           "not_covered": "other report dates or data sources (no exchangeability between editions)",
           "method": "beta-binomial reference distribution of the covered count, Beta(rank, n_cal + 1 - rank) coverage, "
                     "rank = order statistic that SplitConformal selects",
           "split": split, "mondrian": mondrian}
    save_json("conformal_check.json", out)
    return out


def run_coverage_check() -> dict:
    """Rerun only the finite-sample coverage check (needs the saved conformal.json and test_predictions.csv)."""
    t0 = time.perf_counter()
    coverage_check()
    return {"coverage_check": time.perf_counter() - t0}


def run_pool() -> dict:
    """Rerun only the candidate-pool check (needs the saved cv_sanction.json and cv_sanction_folds.csv)."""
    m = D.modelling_frame(D.load())
    t0 = time.perf_counter()
    pool_check(m)
    return {"pool_check": time.perf_counter() - t0}


def run_snapshot() -> dict:
    """Rerun only the snapshot check (needs the saved cv_sanction.json, calibration.json and
    test_predictions.csv of the active study)."""
    m = D.modelling_frame(D.load())
    t0 = time.perf_counter()
    snapshot_check(m, load_json("cv_sanction.json"))
    return {"snapshot": time.perf_counter() - t0}


def run_elapsed() -> dict:
    """Rerun only the elapsed-time baselines (needs the saved cv_sanction.json, calibration.json and
    test_predictions.csv of the active study)."""
    m = D.modelling_frame(D.load())
    t0 = time.perf_counter()
    elapsed_baseline(m)
    return {"elapsed_baseline": time.perf_counter() - t0}


def run_all() -> dict:
    df_all = D.load()
    m = D.modelling_frame(df_all)
    timings = {}
    t0 = time.perf_counter(); profile(df_all); timings["profile"] = time.perf_counter() - t0
    t0 = time.perf_counter(); cv = cv_benchmark(m, D.SANCTION_FEATURES, "sanction"); timings["cv"] = time.perf_counter() - t0
    t0 = time.perf_counter(); pool_check(m); timings["pool_check"] = time.perf_counter() - t0
    t0 = time.perf_counter(); h = heldout(m, cv); timings["heldout"] = time.perf_counter() - t0
    t0 = time.perf_counter(); coverage_check(); timings["coverage_check"] = time.perf_counter() - t0
    t0 = time.perf_counter(); snapshot_check(m, cv); timings["snapshot"] = time.perf_counter() - t0
    t0 = time.perf_counter(); elapsed_baseline(m); timings["elapsed_baseline"] = time.perf_counter() - t0
    t0 = time.perf_counter(); loso(m, cv); timings["loso"] = time.perf_counter() - t0
    t0 = time.perf_counter(); shap_summary(h); timings["shap"] = time.perf_counter() - t0
    t0 = time.perf_counter(); regression_check(m); timings["regression"] = time.perf_counter() - t0
    t0 = time.perf_counter(); status_aware(m); timings["status_aware"] = time.perf_counter() - t0
    return timings
