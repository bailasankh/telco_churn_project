"""
experiments_evaluation.py -- every controlled experiment of the brief.

Run everything :  python -m src.experiments_evaluation --stage all
Run one stage  :  python -m src.experiments_evaluation --stage tune
Stages (in order): audit, verify, compare, scaling, reduction, curves, tune, final

DISCIPLINE (to defend in the oral exam)
---------------------------------------
* Stages audit..tune touch ONLY the training split (5-fold stratified CV).
* The 20 % test split is first used in stage `final`, AFTER the model and the
  decision threshold were chosen on out-of-fold (validation) predictions.
* After the test evaluation no further decision is taken: error analysis and
  robustness tests only DESCRIBE the already-chosen model.
"""
import argparse
import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             brier_score_loss, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, validation_curve

import config
from src.data_preprocessing import (ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES,
                                    build_pipeline, data_audit, get_feature_names,
                                    get_train_test_split)
from src.models import (DISTANCE_BASED, PARAM_GRIDS, default_threshold, get_models,
                        get_scores, has_proba)
from src.scratch_algorithm import verify_against_sklearn

warnings.filterwarnings("ignore")
np.random.seed(config.SEED)
BASELINE = "Baseline (prior)"
BEST_PARAMS_FILE = config.ARTIFACTS / "best_params.json"


# =============================================================================
# Utilities
# =============================================================================
def log(msg: str):
    """Print and append to the automatic experiment log (successes AND failures)."""
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line)
    with open(config.LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_table(df: pd.DataFrame, name: str):
    df.to_csv(config.TAB_DIR / f"{name}.csv")
    log(f"saved table {name}.csv")
    print(df.round(4).to_string(), "\n")


def save_fig(name: str):
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / f"{name}.png", dpi=150)
    plt.close()
    log(f"saved figure {name}.png")


def cv_splitter():
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)


def metrics_at(y, s, thr) -> dict:
    """All metrics for scores `s` at decision threshold `thr` (predict 1 if s >= thr)."""
    y = np.asarray(y)
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),     # TP/(TP+FP)
        "recall": recall_score(y, pred, zero_division=0),           # TP/(TP+FN)
        "f1": f1_score(y, pred, zero_division=0),                   # 2PR/(P+R)
        "roc_auc": roc_auc_score(y, s) if both else np.nan,         # threshold-free ranking quality
        "pr_auc": average_precision_score(y, s) if both else np.nan,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        # expected cost per customer = (FN*C_FN + FP*C_FP) / n
        "cost_per_customer": (fn * config.COST_FN + fp * config.COST_FP) / len(y),
    }


def _fit_fold(pipe, X, y, tr, va):
    m = clone(pipe).fit(X.iloc[tr], y[tr])
    return va, get_scores(m, X.iloc[va]), default_threshold(m)


def evaluate_cv(pipe, X, y):
    """
    5-fold stratified CV. Returns (per-fold metrics DataFrame, out-of-fold scores,
    default threshold). Every fold re-fits the WHOLE pipeline (imputer, clipper,
    scaler, one-hot, selector/PCA, SMOTE, classifier) on its training part only.
    The out-of-fold (OOF) scores are the 'validation data' used for threshold choice.
    """
    y = np.asarray(y)
    res = Parallel(n_jobs=config.N_JOBS)(
        delayed(_fit_fold)(pipe, X, y, tr, va) for tr, va in cv_splitter().split(X, y))
    oof, rows = np.zeros(len(y)), []
    for va, s, thr in res:
        oof[va] = s
        rows.append(metrics_at(y[va], s, thr))
    return pd.DataFrame(rows), oof, thr


def mean_std(df: pd.DataFrame, cols) -> dict:
    return {c: f"{df[c].mean():.3f} ± {df[c].std():.3f}" for c in cols}


# ---- threshold selection on validation data and cost of error ---------------
def cost_curve(y, s):
    """Expected cost per customer for a grid of thresholds (quantiles of the scores)."""
    y = np.asarray(y)
    thr = np.unique(np.concatenate([np.quantile(s, np.linspace(0, 1, 401)), [s.max() + 1e-9]]))
    cost = np.empty_like(thr)
    for i, t in enumerate(thr):
        pred = s >= t
        fn = np.sum(~pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        cost[i] = (fn * config.COST_FN + fp * config.COST_FP) / len(y)
    return thr, cost


def select_threshold(y, s):
    """t* = argmin_t [ C_FN*FN(t) + C_FP*FP(t) ] / n   on VALIDATION (out-of-fold) scores."""
    thr, cost = cost_curve(y, s)
    i = int(np.argmin(cost))
    return float(thr[i]), float(cost[i])


def make_tuned(name, best_params, **kw):
    pipe = build_pipeline(get_models()[name], balance=(name != BASELINE), **kw)
    if name in best_params:
        pipe.set_params(**best_params[name])
    return pipe


def load_best_params():
    if not BEST_PARAMS_FILE.exists():
        raise SystemExit("Run `--stage tune` first (best_params.json missing).")
    return json.loads(BEST_PARAMS_FILE.read_text())


# =============================================================================
# Stage: audit  (missing values, outliers, imbalance, leakage)
# =============================================================================
def stage_audit(Xtr, ytr, **_):
    log("=== AUDIT: missing values / outliers / imbalance / leakage (training data only)")
    a = data_audit(Xtr, ytr)
    save_table(a["missing_per_column"].to_frame("n_missing"), "00_missing_values")
    save_table(a["outliers"], "00_outliers_iqr")
    save_table(a["class_balance"].to_frame(), "00_class_balance")
    save_table(a["leakage"], "00_leakage_screen")
    log(f"duplicated rows in training data: {a['duplicated_rows']} (kept: real customers can share profiles)")
    log("FINDING: 0 IQR outliers in the raw numeric features -> the IQRClipper is a safeguard "
        "that only becomes active under noise/shift (see robustness).")
    log(f"FINDING: churn rate {ytr.mean():.3f} -> imbalance 73:27; accuracy alone is misleading.")

    fig, ax = plt.subplots(1, 4, figsize=(16, 3.5))
    ytr.value_counts().sort_index().plot.bar(ax=ax[0], color=["#4C72B0", "#C44E52"])
    ax[0].set_title("Class balance (0=stay, 1=churn)")
    for k, c in enumerate(NUMERIC_FEATURES):
        for lab, col in [(0, "#4C72B0"), (1, "#C44E52")]:
            ax[k + 1].hist(Xtr.loc[ytr == lab, c].dropna(), bins=30, alpha=.6, color=col, label=str(lab))
        ax[k + 1].set_title(c)
    ax[1].legend(title="Churn")
    save_fig("00_data_overview")


# =============================================================================
# Stage: verify  (scratch tree vs scikit-learn)
# =============================================================================
def stage_verify(Xtr, ytr, Xte, **_):
    log("=== VERIFY scratch Gini tree against sklearn (fit on 75% of TRAIN, compare on the other 25% of TRAIN)")
    # we verify on a validation slice of the TRAINING data, so the test set stays untouched
    from sklearn.model_selection import train_test_split
    from src.data_preprocessing import build_preprocessor
    Xa, Xb, ya, yb = train_test_split(Xtr, ytr, test_size=0.25, stratify=ytr, random_state=config.SEED)
    prep = build_preprocessor(scale=True).fit(Xa)
    A, B = prep.transform(Xa), prep.transform(Xb)
    rows = {}
    for d in (3, 5, 8, None):
        leaf = 1 if d is not None else 5
        rows[f"max_depth={d}, min_leaf={leaf}"] = verify_against_sklearn(
            A, ya.values, B, max_depth=d, min_samples_leaf=leaf, verbose=False)
    save_table(pd.DataFrame(rows).T, "01_scratch_vs_sklearn")


# =============================================================================
# Stage: compare  (baseline + 7 classifiers, default hyper-parameters)
# =============================================================================
def stage_compare(Xtr, ytr, **_):
    log("=== EXP A: baseline vs 7 classifiers (default hyper-parameters, 5-fold CV, scaled + SMOTE)")
    rows = {}
    for name, clf in get_models().items():
        pipe = build_pipeline(clf, balance=(name != BASELINE))
        folds, oof, _t = evaluate_cv(pipe, Xtr, ytr)
        t_opt, c_opt = select_threshold(ytr, oof)
        r = mean_std(folds, ["accuracy", "precision", "recall", "f1", "roc_auc"])
        r["cost/cust @default thr"] = round(folds["cost_per_customer"].mean(), 1)
        r["cost/cust @optimal thr"] = round(c_opt, 1)
        rows[name] = r
        log(f"{name:22s} AUC {r['roc_auc']}  recall {r['recall']}  cost@opt {c_opt:.1f}")
    save_table(pd.DataFrame(rows).T, "02_model_comparison_default")
    log("FINDING: the baseline reaches ~73% accuracy with recall 0 -> accuracy is not acceptable as the goal.")


# =============================================================================
# Stage: scaling  (raw vs scaled features)
# =============================================================================
def stage_scaling(Xtr, ytr, **_):
    log("=== EXP 1: raw vs scaled features (KNN, SVM are distance-based; LR, DT are controls)")
    save_table(Xtr[NUMERIC_FEATURES].describe().T[["min", "mean", "max", "std"]], "03_numeric_ranges")
    rows = []
    # (label, model, use_SMOTE). The last row is a CONTROL: a tree WITHOUT SMOTE.
    plan = [("KNN", "KNN", True), ("SVM (RBF)", "SVM (RBF)", True),
            ("Logistic Regression", "Logistic Regression", True),
            ("Decision Tree", "Decision Tree", True),
            ("Decision Tree (no SMOTE)", "Decision Tree", False)]
    for label, name, smote in plan:
        for scale in (False, True):
            pipe = build_pipeline(get_models()[name], scale=scale, balance=smote)
            folds, _o, _t = evaluate_cv(pipe, Xtr, ytr)
            rows.append({"model": label, "features": "scaled" if scale else "raw",
                         "roc_auc": folds.roc_auc.mean(), "roc_auc_std": folds.roc_auc.std(),
                         "f1": folds.f1.mean(), "recall": folds.recall.mean(),
                         "distance_based": name in DISTANCE_BASED})
    df = pd.DataFrame(rows)
    save_table(df.set_index(["model", "features"]), "03_raw_vs_scaled")
    piv = df.pivot(index="model", columns="features", values="roc_auc")
    piv.plot.bar(rot=20, figsize=(8, 4.5)); plt.ylabel("CV ROC-AUC"); plt.ylim(0.5, 0.9)
    plt.title("Raw vs scaled features"); save_fig("03_raw_vs_scaled")
    log("EXPLANATION: TotalCharges spans 0-8.7k while dummies are 0/1 -> Euclidean distance "
        "d^2 = sum (x_i - x'_i)^2 is dominated by TotalCharges/tenure/MonthlyCharges in KNN, in the RBF kernel "
        "exp(-gamma d^2) and in SMOTE's neighbour search. A tree split compares ONE feature to a threshold, so "
        "monotonic rescaling cannot change a tree: the 'Decision Tree (no SMOTE)' control is (almost) identical for "
        "raw/scaled (diff ~0.001 = float tie-breaking). The larger difference of the SMOTE tree comes from SMOTE itself (it is distance-based).")


# =============================================================================
# Stage: reduction  (all features vs SelectKBest(MI) vs PCA)
# =============================================================================
def stage_reduction(Xtr, ytr, **_):
    log("=== EXP 2: all features vs SelectKBest(mutual information) vs PCA (fit inside each CV fold)")
    variants = [("all (46)", None, None)]
    variants += [(f"MI top-{k}", "kbest", k) for k in (5, 10, 20, 30)]
    variants += [(f"PCA {n}", "pca", n) for n in (5, 10, 20, 0.95)]
    rows = []
    for name in ["Logistic Regression", "KNN", "Random Forest"]:
        for label, red, n in variants:
            pipe = build_pipeline(get_models()[name], reducer=red, n_components=n)
            folds, _o, _t = evaluate_cv(pipe, Xtr, ytr)
            rows.append({"model": name, "features": label, "roc_auc": folds.roc_auc.mean(),
                         "roc_auc_std": folds.roc_auc.std(), "f1": folds.f1.mean(),
                         "recall": folds.recall.mean()})
            log(f"{name:20s} {label:10s} AUC {folds.roc_auc.mean():.3f}")
    df = pd.DataFrame(rows)
    save_table(df.set_index(["model", "features"]), "04_feature_reduction")
    piv = df.pivot(index="features", columns="model", values="roc_auc").loc[[v[0] for v in variants]]
    piv.plot(marker="o", figsize=(8, 4), rot=30); plt.ylabel("CV ROC-AUC")
    plt.title("All features vs selected subset vs PCA"); save_fig("04_feature_reduction")

    # which 10 features does MI choose? (fit on the full TRAINING set only)
    pipe = build_pipeline(get_models()["Logistic Regression"], reducer="kbest", n_components=10).fit(Xtr, ytr)
    names = np.array(get_feature_names(pipe))
    mask = pipe.named_steps["select"].get_support()
    log(f"MI top-10 features: {list(names[mask])}")
    pd.Series(names[mask], name="selected_feature").to_csv(config.TAB_DIR / "04_mi_top10_features.csv")


# =============================================================================
# Stage: curves  (validation curves: under- / over-fitting)
# =============================================================================
def stage_curves(Xtr, ytr, **_):
    log("=== EXP 3a: validation curves -> demonstrate UNDERFITTING and OVERFITTING")
    specs = {
        "KNN": ("clf__n_neighbors", [1, 3, 5, 9, 15, 25, 51, 101, 201, 501, 1001, 2501], "k  (log scale; large k = simpler, complexity grows to the right)"),
        "Decision Tree": ("clf__max_depth", [1, 2, 3, 4, 5, 6, 8, 10, 14, 20], "max_depth"),
        "Random Forest": ("clf__max_depth", [1, 2, 3, 5, 8, 12, 20, 30], "max_depth"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    all_rows = []
    for ax, (name, (param, rng_, xlabel)) in zip(axes, specs.items()):
        pipe = build_pipeline(get_models()[name])
        tr, va = validation_curve(pipe, Xtr, ytr, param_name=param, param_range=rng_, cv=cv_splitter(),
                                  scoring="roc_auc", n_jobs=config.N_JOBS)
        tm, ts, vm, vs = tr.mean(1), tr.std(1), va.mean(1), va.std(1)
        ax.plot(rng_, tm, "o-", label="train"); ax.fill_between(rng_, tm - ts, tm + ts, alpha=.2)
        ax.plot(rng_, vm, "s-", label="validation"); ax.fill_between(rng_, vm - vs, vm + vs, alpha=.2)
        if name == "KNN":
            ax.set_xscale("log"); ax.invert_xaxis()      # left = complex (k=1), right = simple
        ax.set_title(name); ax.set_xlabel(xlabel); ax.set_ylabel("ROC-AUC"); ax.legend()
        for p, a, b in zip(rng_, tm, vm):
            all_rows.append({"model": name, param: p, "train_auc": a, "val_auc": b, "gap": a - b})
        # automatic verdict -----------------------------------------------------------
        simple = 0 if name != "KNN" else -1
        complex_ = -1 if name != "KNN" else 0
        best = int(np.argmax(vm))
        log(f"{name}: best validation AUC {vm[best]:.3f} at {param}={rng_[best]}")
        drop, gap = vm[best] - vm[simple], tm[complex_] - vm[complex_]
        under = "CLEAR underfitting" if drop > 0.05 else ("mild underfitting" if drop > 0.01 else "no underfitting in this range")
        over = "CLEAR overfitting" if gap > 0.15 else ("mild overfitting" if gap > 0.05 else "no overfitting")
        log(f"   simplest model ({param}={rng_[simple]}): train {tm[simple]:.3f} / val {vm[simple]:.3f} "
            f"(val {drop:.3f} below best) -> {under} (high bias)")
        log(f"   most complex   ({param}={rng_[complex_]}): train {tm[complex_]:.3f} / val {vm[complex_]:.3f} "
            f"(gap {gap:.3f}) -> {over} (high variance)")
    save_fig("05_validation_curves")
    save_table(pd.DataFrame(all_rows).set_index(["model"]), "05_validation_curves")


# =============================================================================
# Stage: tune  (GridSearchCV for every model)
# =============================================================================
def stage_tune(Xtr, ytr, **_):
    log("=== EXP 3b: hyper-parameter tuning, GridSearchCV (5-fold stratified, scoring = ROC-AUC)")
    best, summary = {}, []
    for name, grid in PARAM_GRIDS.items():
        gs = GridSearchCV(build_pipeline(get_models()[name]), grid, cv=cv_splitter(), scoring="roc_auc",
                          n_jobs=config.N_JOBS, refit=False, return_train_score=True, error_score="raise")
        gs.fit(Xtr, ytr)
        res = pd.DataFrame(gs.cv_results_)
        i = int(res["rank_test_score"].idxmin())
        best[name] = {k: (None if v is None else (v.item() if hasattr(v, "item") else v))
                      for k, v in res.loc[i, "params"].items()}
        summary.append({"model": name, "best_params": json.dumps(best[name]),
                        "cv_val_auc": res.loc[i, "mean_test_score"],
                        "cv_train_auc": res.loc[i, "mean_train_score"],
                        "train_val_gap": res.loc[i, "mean_train_score"] - res.loc[i, "mean_test_score"],
                        "n_configs": len(res)})
        log(f"{name:20s} best {best[name]}  val AUC {res.loc[i, 'mean_test_score']:.3f}")
    BEST_PARAMS_FILE.write_text(json.dumps(best, indent=2))
    save_table(pd.DataFrame(summary).set_index("model"), "06_tuning_summary")


# =============================================================================
# Stage: final  (selection, threshold, TEST evaluation, errors, robustness, export)
# =============================================================================
def _confusion_grid(cms, titles, fname, suptitle):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, cm, t in zip(axes.ravel(), cms, titles):
        ConfusionMatrixDisplay(cm, display_labels=["stay", "churn"]).plot(ax=ax, colorbar=False, values_format="d")
        ax.set_title(t, fontsize=10)
    for ax in axes.ravel()[len(cms):]:
        ax.axis("off")
    fig.suptitle(suptitle); save_fig(fname)


def bootstrap_ci(y, s, thr, n_boot=1000):
    """Percentile bootstrap (resample test customers with replacement) -> 95% CI."""
    rng = np.random.default_rng(config.SEED)
    y = np.asarray(y); out = {"roc_auc": [], "recall": [], "precision": [], "cost_per_customer": []}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        m = metrics_at(y[idx], s[idx], thr)
        for k in out:
            out[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}


def segment_table(X, y, s, thr, col, binned=None):
    g = binned if binned is not None else X[col]
    rows = []
    for key, idx in pd.Series(np.arange(len(y))).groupby(g.values, observed=True):
        i = idx.values; yy = np.asarray(y)[i]; pred = (s[i] >= thr).astype(int)
        fn = np.sum((pred == 0) & (yy == 1)); fp = np.sum((pred == 1) & (yy == 0))
        rows.append({"segment": f"{col}={key}", "n": len(i), "churn_rate": yy.mean(),
                     "recall": recall_score(yy, pred, zero_division=0) if yy.sum() else np.nan,
                     "false_positive_rate": fp / max((yy == 0).sum(), 1),
                     "cost_per_customer": (fn * config.COST_FN + fp * config.COST_FP) / len(i)})
    return pd.DataFrame(rows)


def robustness(model, thr, Xte, yte, Xtr):
    log("=== EXP 5: robustness on COPIES of the test data (model + threshold are frozen)")
    rng = np.random.default_rng(config.SEED)
    yte = np.asarray(yte)
    std = Xtr[NUMERIC_FEATURES].std()
    clean = metrics_at(yte, get_scores(model, Xte), thr)
    rows = [{"scenario": "clean", "level": 0.0, **{k: clean[k] for k in ["roc_auc", "recall", "precision", "f1", "cost_per_customer"]}, "std_auc": 0.0}]

    def run(scen, level, make_copy, reps=5):
        ms = [metrics_at(yte, get_scores(model, make_copy()), thr) for _ in range(reps)]
        r = {k: np.mean([m[k] for m in ms]) for k in ["roc_auc", "recall", "precision", "f1", "cost_per_customer"]}
        rows.append({"scenario": scen, "level": level, **r, "std_auc": np.std([m["roc_auc"] for m in ms])})

    for frac in (0.05, 0.10, 0.20, 0.40):                         # (a) missing cells (MCAR)
        run("missing values (fraction of cells)", frac,
            lambda f=frac: Xte.mask(rng.random(Xte.shape) < f))
    for sg in (0.1, 0.25, 0.5, 1.0):                               # (b) Gaussian noise, sigma = sg * train std
        def noisy(sg=sg):
            Xc = Xte.copy()
            for c in NUMERIC_FEATURES:
                Xc[c] = np.clip(Xte[c] + rng.normal(0, sg * std[c], len(Xte)), 0, None)
            return Xc
        run("gaussian noise (sigma / train std)", sg, noisy)

    def shifted(f_price=1.0, f_tenure=1.0):                        # (c) covariate shift
        Xc = Xte.copy()
        Xc["MonthlyCharges"] *= f_price
        Xc["tenure"] = np.floor(Xc["tenure"] * f_tenure)
        Xc["TotalCharges"] = Xc["TotalCharges"] * f_price * f_tenure
        return Xc
    run("shift: prices x1.2", 1.2, lambda: shifted(f_price=1.2), reps=1)
    run("shift: tenure x0.5 (newer customers)", 0.5, lambda: shifted(f_tenure=0.5), reps=1)
    for col, val in [("Contract", "Month-to-month"), ("Contract", "Two year")]:   # (d) sub-population shift
        m = (Xte[col] == val).values
        mm = metrics_at(yte[m], get_scores(model, Xte[m]), thr)
        rows.append({"scenario": f"sub-population {col}={val}", "level": float(m.mean()),
                     **{k: mm[k] for k in ["roc_auc", "recall", "precision", "f1", "cost_per_customer"]}, "std_auc": 0.0})
    df = pd.DataFrame(rows).set_index("scenario")
    save_table(df, "10_robustness")
    # failure cases -> log
    for sc, r in df.iterrows():
        if sc == "clean":
            continue
        d_auc, d_cost = r.roc_auc - clean["roc_auc"], r.cost_per_customer / clean["cost_per_customer"] - 1
        if d_auc < -0.02 or d_cost > 0.10:
            log(f"FAILURE CASE: {sc} level={r.level:g}: AUC {r.roc_auc:.3f} ({d_auc:+.3f}), "
                f"cost/customer {r.cost_per_customer:.1f} ({d_cost:+.0%})")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, key, title in [(ax[0], "missing values (fraction of cells)", "Missing values"),
                          (ax[1], "gaussian noise (sigma / train std)", "Gaussian noise")]:
        d = pd.concat([df.loc[["clean"]], df.loc[[key]]]).reset_index()
        a.plot(d.level, d.roc_auc, "o-", label="ROC-AUC"); a.set_xlabel(title + " level"); a.set_ylabel("ROC-AUC")
        b = a.twinx(); b.plot(d.level, d.cost_per_customer, "rs--", label="cost/customer")
        b.set_ylabel("cost per customer", color="r"); a.set_title(f"Robustness: {title}")
    save_fig("10_robustness")


def stage_final(Xtr, ytr, Xte, yte, **_):
    best_params = load_best_params()
    ytr_a, yte_a = np.asarray(ytr), np.asarray(yte)
    log("=== EXP 4: evaluate tuned models on VALIDATION (out-of-fold) predictions")
    names = [BASELINE] + list(PARAM_GRIDS)
    oof, rows, rows_opt, cms_def, cms_opt, titles = {}, {}, {}, [], [], []
    for n in names:
        pipe = make_tuned(n, best_params)
        folds, o, thr0 = evaluate_cv(pipe, Xtr, ytr)
        oof[n] = (o, thr0)
        t_opt, c_opt = select_threshold(ytr_a, o)
        rows[n] = {**mean_std(folds, ["precision", "recall", "f1", "roc_auc"]),
                   "cost/cust": round(folds.cost_per_customer.mean(), 1)}
        m = metrics_at(ytr_a, o, t_opt)
        rows_opt[n] = {"threshold": round(t_opt, 3), "precision": m["precision"], "recall": m["recall"],
                       "f1": m["f1"], "roc_auc": m["roc_auc"], "cost/cust": c_opt}
        cms_def.append(confusion_matrix(ytr_a, (o >= thr0).astype(int)))
        cms_opt.append(confusion_matrix(ytr_a, (o >= t_opt).astype(int)))
        titles.append(n)
    save_table(pd.DataFrame(rows).T, "07_tuned_models_default_threshold")
    save_table(pd.DataFrame(rows_opt).T, "07_tuned_models_cost_optimal_threshold")
    _confusion_grid(cms_def, titles, "07_confusion_default_threshold", "Validation (OOF) confusion matrices, DEFAULT threshold")
    _confusion_grid(cms_opt, titles, "07_confusion_cost_optimal_threshold", "Validation (OOF) confusion matrices, COST-OPTIMAL threshold")

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for n in names:
        fpr, tpr, _ = roc_curve(ytr_a, oof[n][0]); ax[0].plot(fpr, tpr, label=f"{n} ({roc_auc_score(ytr_a, oof[n][0]):.3f})")
        p, r, _ = precision_recall_curve(ytr_a, oof[n][0]); ax[1].plot(r, p, label=n)
    ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].set_title("ROC (out-of-fold)"); ax[0].legend(fontsize=8)
    ax[1].axhline(ytr_a.mean(), color="k", ls=":"); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Precision-Recall (out-of-fold)")
    save_fig("07_roc_pr_curves")

    # ---- model selection: lowest validation cost at its own optimal threshold ----
    cand = {n: rows_opt[n]["cost/cust"] for n in names if n != BASELINE}
    chosen = min(cand, key=cand.get)
    close = [n for n in cand if cand[n] - cand[chosen] < 1.0]
    log(f"MODEL SELECTION: '{chosen}' has the lowest validation cost/customer ({cand[chosen]:.1f}). "
        f"(Caveat: the threshold of each model is tuned on the same OOF scores -> small optimistic bias, equal for all.)")
    if len(close) > 1:
        log(f"NOTE: {close} are within 1.0 cost/customer of each other -> differences are smaller than the CV/bootstrap "
            f"noise; the choice is a tie-break among near-equivalent models. Prefer the simpler / more interpretable one "
            f"if you wish (set config.FORCE_MODEL).")
    if config.FORCE_MODEL:
        chosen = config.FORCE_MODEL
        log(f"MANUAL OVERRIDE: using '{chosen}' (config.FORCE_MODEL).")
    o, thr0 = oof[chosen]
    thr, c_val = select_threshold(ytr_a, o)

    # ---- threshold figure ------------------------------------------------------------
    ts, cs = cost_curve(ytr_a, o)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(ts, cs); ax[0].axvline(thr, color="g", ls="--", label=f"chosen t={thr:.3f}")
    ax[0].axvline(thr0, color="gray", ls=":", label=f"default t={thr0}")
    if has_proba(make_tuned(chosen, best_params)):
        ax[0].axvline(config.COST_FP / (config.COST_FP + config.COST_FN), color="orange", ls="-.",
                      label="Bayes t*=C_FP/(C_FP+C_FN) (if calibrated)")
    ax[0].set_xlabel("threshold"); ax[0].set_ylabel("expected cost / customer"); ax[0].set_title(f"{chosen}: cost vs threshold (validation)"); ax[0].legend(fontsize=8)
    pr = [(metrics_at(ytr_a, o, t)["precision"], metrics_at(ytr_a, o, t)["recall"]) for t in ts]
    ax[1].plot(ts, [p for p, _ in pr], label="precision"); ax[1].plot(ts, [r for _, r in pr], label="recall")
    ax[1].axvline(thr, color="g", ls="--"); ax[1].set_xlabel("threshold"); ax[1].legend(); ax[1].set_title("Precision / recall trade-off")
    save_fig("08_threshold_selection")
    log(f"CHOSEN THRESHOLD (validation, cost-based) = {thr:.4f}; default would be {thr0}; "
        f"validation cost {c_val:.1f} vs {metrics_at(ytr_a, o, thr0)['cost_per_customer']:.1f} at default")

    # ---- FIRST AND ONLY decision-free use of the test set ---------------------------
    log("=== FINAL TEST EVALUATION (test set used for the first time)")
    final = make_tuned(chosen, best_params).fit(Xtr, ytr)
    s_te = get_scores(final, Xte)
    res = {"default threshold": metrics_at(yte_a, s_te, thr0), "cost-optimal threshold": metrics_at(yte_a, s_te, thr)}
    base = make_tuned(BASELINE, best_params).fit(Xtr, ytr)
    res["baseline (prior)"] = metrics_at(yte_a, get_scores(base, Xte), 0.5)
    n_pos, n_neg = int(yte_a.sum()), int((yte_a == 0).sum())
    res["policy: contact nobody"] = metrics_at(yte_a, np.zeros(len(yte_a)), 0.5)
    res["policy: contact everybody"] = metrics_at(yte_a, np.ones(len(yte_a)), 0.5)
    test_df = pd.DataFrame(res).T[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "TN", "FP", "FN", "TP", "cost_per_customer"]]
    save_table(test_df, "09_test_results")
    ci = bootstrap_ci(yte_a, s_te, thr)
    save_table(pd.DataFrame(ci, index=["ci95_low", "ci95_high"]).T, "09_test_bootstrap_ci")
    cms = [confusion_matrix(yte_a, (s_te >= thr0).astype(int)), confusion_matrix(yte_a, (s_te >= thr).astype(int))]
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for a, cm, t in zip(ax, cms, [f"default threshold {thr0}", f"cost-optimal threshold {thr:.3f}"]):
        ConfusionMatrixDisplay(cm, display_labels=["stay", "churn"]).plot(ax=a, colorbar=False, values_format="d"); a.set_title(t)
    fig.suptitle(f"TEST confusion matrices - {chosen}"); save_fig("09_test_confusion")

    # ---- calibration (are the scores real probabilities?) ----------------------------
    if has_proba(final):
        bins = pd.qcut(s_te, 8, duplicates="drop")
        cal = pd.DataFrame({"s": s_te, "y": yte_a, "b": bins}).groupby("b", observed=True).agg(
            mean_score=("s", "mean"), observed_churn=("y", "mean"), n=("y", "size"))
        save_table(cal, "09_calibration_table")
        log(f"CALIBRATION: Brier score {brier_score_loss(yte_a, s_te):.3f} (prior-only baseline "
            f"{brier_score_loss(yte_a, np.full(len(yte_a), ytr_a.mean())):.3f}). Score vs observed rate "
            f"differ (SMOTE shifts priors) -> do NOT present scores as probabilities.")
        plt.figure(figsize=(5, 5)); plt.plot([0, 1], [0, 1], "k:", label="perfect calibration")
        plt.plot(cal.mean_score, cal.observed_churn, "o-", label=chosen); plt.xlabel("mean predicted score"); plt.ylabel("observed churn rate")
        plt.title("Reliability diagram (test)"); plt.legend(); save_fig("09_calibration")

    # ---- error analysis ---------------------------------------------------------------
    log("=== ERROR ANALYSIS (description only - no more decisions)")
    seg = pd.concat([
        segment_table(Xte, yte_a, s_te, thr, "Contract"),
        segment_table(Xte, yte_a, s_te, thr, "InternetService"),
        segment_table(Xte, yte_a, s_te, thr, "PaymentMethod"),
        segment_table(Xte, yte_a, s_te, thr, "tenure_bin", pd.cut(Xte["tenure"], [-1, 6, 12, 24, 48, 100])),
        segment_table(Xte, yte_a, s_te, thr, "SeniorCitizen"),
    ]).set_index("segment")
    save_table(seg, "11_error_analysis_segments")
    worst = seg.sort_values("cost_per_customer", ascending=False).head(3).index.tolist()
    log(f"Highest-cost segments: {worst}")
    fn_idx = np.where((yte_a == 1) & (s_te < thr))[0]
    fn_df = Xte.iloc[fn_idx].assign(score=s_te[fn_idx]).sort_values("score").head(15)
    save_table(fn_df, "11_missed_churners_top15")
    pi = permutation_importance(final, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=config.SEED)
    imp = pd.Series(pi.importances_mean, index=Xte.columns).sort_values(ascending=False)
    save_table(imp.to_frame("auc_drop_when_shuffled"), "11_permutation_importance")
    imp.head(10)[::-1].plot.barh(figsize=(6, 4)); plt.xlabel("ROC-AUC drop when feature is shuffled")
    plt.title("Permutation importance (test, descriptive)"); save_fig("11_permutation_importance")

    robustness(final, thr, Xte, yte, Xtr)

    # ---- export for the Streamlit app --------------------------------------------------
    o_sorted = np.sort(o)
    bins = pd.qcut(o, 10, duplicates="drop")
    emp = pd.DataFrame({"s": o, "y": ytr_a, "b": bins}).groupby("b", observed=True).agg(
        upper=("s", "max"), rate=("y", "mean"), n=("y", "size"))
    meta = {
        "model_name": chosen, "threshold": thr, "default_threshold": thr0, "has_proba": has_proba(final),
        "cost_fn": config.COST_FN, "cost_fp": config.COST_FP, "best_params": best_params.get(chosen, {}),
        "numeric_ranges": {c: {"min": float(Xtr[c].min()), "max": float(Xtr[c].max()), "median": float(Xtr[c].median())} for c in NUMERIC_FEATURES},
        "categorical_options": {c: sorted(Xtr[c].dropna().unique().tolist()) for c in CATEGORICAL_FEATURES},
        "test_metrics": {k: float(v) for k, v in res["cost-optimal threshold"].items()},
        "test_ci95": ci, "oof_scores_sorted": o_sorted.tolist(),
        "oof_bins": {"upper": emp["upper"].tolist(), "rate": emp["rate"].tolist(), "n": emp["n"].tolist()},
        "n_train": int(len(ytr_a)), "n_test": int(len(yte_a)), "train_churn_rate": float(ytr_a.mean()),
    }
    joblib.dump(final, config.ARTIFACTS / "final_model.joblib")
    (config.ARTIFACTS / "model_meta.json").write_text(json.dumps(meta))
    Xte.assign(Churn_actual=yte_a).sample(60, random_state=config.SEED).to_csv(config.ARTIFACTS / "demo_customers.csv", index=False)
    log(f"exported final_model.joblib ({chosen}), model_meta.json, demo_customers.csv")


# =============================================================================
STAGES = {"audit": stage_audit, "verify": stage_verify, "compare": stage_compare, "scaling": stage_scaling,
          "reduction": stage_reduction, "curves": stage_curves, "tune": stage_tune, "final": stage_final}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all"] + list(STAGES))
    a = ap.parse_args()
    Xtr, Xte, ytr, yte = get_train_test_split()
    log(f"train {Xtr.shape}, test {Xte.shape}, churn rate train {ytr.mean():.3f} / test {yte.mean():.3f}, seed {config.SEED}")
    for name in (STAGES if a.stage == "all" else [a.stage]):
        t = time.time()
        STAGES[name](Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
        log(f"--- stage '{name}' finished in {time.time() - t:.0f}s\n")


if __name__ == "__main__":
    main()
