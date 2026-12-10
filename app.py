"""
app.py -- Streamlit decision-support interface for the churn model.

Run (from the project root, after `python -m src.experiments_evaluation --stage all`):
    streamlit run app.py

What it shows: a decision (contact / don't contact), the raw model score, the
customer's RANK among training customers, and the OBSERVED churn rate of training
customers with similar scores. It deliberately does NOT call the score a probability.
"""
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import config
# These imports are required so joblib can un-pickle the custom classes in the pipeline.
from src.data_preprocessing import (ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, IQRClipper)  # noqa: F401
from src.models import ScratchTreeClassifier, get_scores  # noqa: F401

st.set_page_config(page_title="Churn decision support", page_icon="📉", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load(config.ARTIFACTS / "final_model.joblib")
    meta = json.loads((config.ARTIFACTS / "model_meta.json").read_text())
    demo = pd.read_csv(config.ARTIFACTS / "demo_customers.csv")
    return model, meta, demo


if not (config.ARTIFACTS / "final_model.joblib").exists():
    st.error("No trained model found. Run `python -m src.experiments_evaluation --stage all` first.")
    st.stop()

model, meta, demo = load_artifacts()
thr = meta["threshold"]
oof_sorted = np.array(meta["oof_scores_sorted"])
bins = meta["oof_bins"]


# ------------------------------------------------------------------ helpers
def interpret(score: float) -> dict:
    """Calibration-free context for a raw score, computed from out-of-fold training scores."""
    pct = float(np.searchsorted(oof_sorted, score, side="right") / len(oof_sorted))
    i = next((k for k, u in enumerate(bins["upper"]) if score <= u), len(bins["upper"]) - 1)
    return {"percentile": pct, "bin_rate": bins["rate"][i], "bin_n": bins["n"][i]}


def clean_input(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "SeniorCitizen" in df and pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df[ALL_FEATURES]


def load_demo():
    row = demo.sample(1).iloc[0]
    for f in ALL_FEATURES:
        st.session_state[f"in_{f}"] = row[f] if f in CATEGORICAL_FEATURES else float(row[f])
    st.session_state["demo_truth"] = int(row["Churn_actual"])


# ------------------------------------------------------------------ layout
st.title("📉 Customer churn - decision support")
st.caption(f"Model: **{meta['model_name']}** · decision threshold on the raw score: **{thr:.3f}** "
           f"(chosen on validation data from the cost of errors: FN = {meta['cost_fn']:.0f}, FP = {meta['cost_fp']:.0f}).")
st.warning("⚠️ The score is a **ranking score, not a calibrated probability**. Use it to prioritise customers for a "
           "retention call, not to predict 'x % chance of leaving'. See the *Limitations* tab.")

tab1, tab2, tab3 = st.tabs(["Single customer", "Batch (CSV)", "Model card & limitations"])

# ============================ Tab 1: single prediction ============================
with tab1:
    st.button("🎲 Load a random demo customer (from held-out data)", on_click=load_demo)
    cols = st.columns(3)
    values = {}
    rng_ = meta["numeric_ranges"]
    for k, f in enumerate(NUMERIC_FEATURES):
        with cols[0]:
            r = rng_[f]
            if f == "tenure":
                values[f] = st.number_input("tenure (months)", min_value=0.0, step=1.0, key=f"in_{f}", value=r["median"])
            elif f == "MonthlyCharges":
                values[f] = st.number_input("MonthlyCharges", min_value=0.0, step=1.0, key=f"in_{f}", value=r["median"])
            else:
                unknown = st.checkbox("TotalCharges unknown (treat as missing)", key="tc_unknown")
                tot = st.number_input("TotalCharges", min_value=0.0, step=10.0, key=f"in_{f}", value=r["median"], disabled=unknown)
                values[f] = np.nan if unknown else tot
    for k, f in enumerate(CATEGORICAL_FEATURES):
        with cols[1 + k % 2]:
            values[f] = st.selectbox(f, meta["categorical_options"][f], key=f"in_{f}")

    # input sanity checks (statistical limitations made visible)
    notes = []
    for f in NUMERIC_FEATURES:
        v, r = values[f], rng_[f]
        if not np.isnan(v) and (v < r["min"] or v > r["max"]):
            notes.append(f"{f}={v:g} is OUTSIDE the training range [{r['min']:g}, {r['max']:g}] -> extrapolation, unreliable.")
    if not np.isnan(values["TotalCharges"]) and abs(values["TotalCharges"] - values["tenure"] * values["MonthlyCharges"]) > 0.5 * max(values["TotalCharges"], 1):
        notes.append("TotalCharges is inconsistent with tenure x MonthlyCharges (check the inputs).")
    for n in notes:
        st.warning(n)

    if st.button("Predict", type="primary"):
        X = clean_input(pd.DataFrame([values]))
        score = float(get_scores(model, X)[0])
        ctx = interpret(score)
        flag = score >= thr
        c1, c2, c3 = st.columns(3)
        c1.metric("Decision", "📞 CONTACT" if flag else "No action", help="score >= threshold")
        c2.metric("Raw model score" + (" (probability-like)" if meta["has_proba"] else " (SVM margin)"),
                  f"{score:.3f}", f"threshold {thr:.3f}", delta_color="off")
        c3.metric("Rank among training customers", f"top {100 * (1 - ctx['percentile']):.0f} %",
                  help="share of training customers (out-of-fold) with a LOWER score = "
                       f"{100 * ctx['percentile']:.0f} %")
        r = ctx["bin_rate"]
        st.info(f"**Observed evidence (not a probability):** among {ctx['bin_n']} training customers with similar scores "
                f"(cross-validation), **{100 * r:.0f} %** actually churned.")
        exp_no, exp_yes = r * meta["cost_fn"], (1 - r) * meta["cost_fp"]
        st.caption(f"Rough expected cost using that observed rate: do nothing ≈ {exp_no:.0f}, contact ≈ {exp_yes:.0f} "
                   f"(cost model: FN={meta['cost_fn']:.0f}, FP={meta['cost_fp']:.0f}). Based on a noisy, binned rate.")
        if "demo_truth" in st.session_state:
            st.caption(f"(Demo customer's actual outcome in the data: {'churned' if st.session_state['demo_truth'] else 'stayed'}.)")

# ============================ Tab 2: batch ============================
with tab2:
    st.write("Upload a CSV with the columns: `" + "`, `".join(ALL_FEATURES) + "` (customerID optional).")
    st.download_button("Download example CSV", demo.drop(columns="Churn_actual").to_csv(index=False), "example_customers.csv")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        raw = pd.read_csv(up)
        missing_cols = [c for c in ALL_FEATURES if c not in raw.columns]
        if missing_cols:
            st.error(f"Missing columns: {missing_cols}")
        else:
            X = clean_input(raw)
            sc = get_scores(model, X)
            out = raw.copy()
            out["score"] = sc
            out["decision"] = np.where(sc >= thr, "CONTACT", "no action")
            out["rank_percentile"] = np.searchsorted(oof_sorted, sc, side="right") / len(oof_sorted)
            st.write(f"{(sc >= thr).sum()} of {len(out)} customers flagged. "
                     f"Missing cells in upload: {int(X.isna().sum().sum())} (imputed with training statistics).")
            st.dataframe(out.sort_values("score", ascending=False), use_container_width=True)
            st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv")

# ============================ Tab 3: model card ============================
with tab3:
    tm, ci = meta["test_metrics"], meta["test_ci95"]
    st.subheader("Held-out test performance (at the chosen threshold)")
    st.table(pd.DataFrame({
        "metric": ["ROC-AUC", "Recall", "Precision", "F1", "Expected cost / customer"],
        "value": [f"{tm['roc_auc']:.3f}", f"{tm['recall']:.3f}", f"{tm['precision']:.3f}", f"{tm['f1']:.3f}", f"{tm['cost_per_customer']:.1f}"],
        "95 % bootstrap CI": [f"{ci['roc_auc'][0]:.3f} - {ci['roc_auc'][1]:.3f}", f"{ci['recall'][0]:.3f} - {ci['recall'][1]:.3f}",
                              f"{ci['precision'][0]:.3f} - {ci['precision'][1]:.3f}", "-",
                              f"{ci['cost_per_customer'][0]:.1f} - {ci['cost_per_customer'][1]:.1f}"],
    }))
    st.subheader("Limitations - read before using")
    st.markdown(f"""
1. **Scores are not calibrated probabilities.** Training used SMOTE (synthetic minority oversampling), which shifts the
   class prior, and the threshold is deliberately low because a missed churner costs {meta['cost_fn'] / meta['cost_fp']:.0f}x a false alarm.
   Use the rank and the *observed* churn rate of similar training customers instead of reading the score as a probability.
2. **High recall comes at low precision.** At this threshold only about {100 * tm['precision']:.0f} % of flagged customers actually
   churn; about {100 * (1 - tm['precision']):.0f} % of retention offers go to customers who would have stayed. This is the intended trade-off
   under the assumed costs - change `COST_FN` / `COST_FP` in `config.py` and re-run if your real costs differ.
3. **Limited sample size.** The test set has {meta['n_test']} customers (~{int(round(meta['n_test'] * meta['train_churn_rate']))} churners). The confidence intervals above are wide, and
   the top models differ by less than that noise: the model choice is a tie-break, not a proven winner.
4. **No temporal validation.** A random stratified split was used; the data have no timestamps. Real-world performance can be lower
   when customer behaviour, prices or competitors change (see the distribution-shift tests in the report).
5. **Robustness limits.** Performance degrades with >20 % missing values and with sub-populations such as two-year-contract customers (see `reports/tables/10_robustness.csv`). Inputs outside the training range are extrapolations.
6. **Association, not causation.** Contract type and tenure dominate the predictions; changing them for a customer is not guaranteed to change churn.
7. **Fairness.** Demographic features (gender, senior citizen) are inputs. Audit error rates per group before any real deployment.
8. **Single company, single snapshot** (IBM sample Telco dataset). Do not transfer to another business without re-training and re-validating.
9. This is a decision *support* tool for a course project: a human should make the final decision.
""")
