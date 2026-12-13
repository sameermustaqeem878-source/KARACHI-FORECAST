"""SHAP and LIME explanations of the champion models -> `explanations` table (shown in the dashboard).

Run:  python -m src.explain          (set STORE_BACKEND=hopsworks to use the real data and models)

SHAP: average impact of every feature on the predicted 24 h change, over 120 recent hours.
LIME: why the NEWEST forecast looks like this (a small linear model fitted around the newest hour).
Only ridge / random-forest champions that beat the naive baseline are explained (the others are not what the
Forecast Agent serves).
"""
import uuid

import numpy as np
import pandas as pd

from src import registry, store

METRICS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]
N_SHAP, N_BG = 120, 100            # hours explained with SHAP / background hours
LIME_SAMPLES = 1500
TOP_SHAP, TOP_LIME = 15, 12
RECENT_HOURS = 24 * 60


def _predict_fn(bundle):
    """Function: feature matrix -> predicted 24 h change of every target (n rows x n targets)."""
    names, model = bundle["features"], bundle["model"]

    def f(X):
        return np.asarray(model.predict(pd.DataFrame(np.asarray(X, dtype=float), columns=names)))
    return f


def explain_bundle(bundle, metrics, all_df, run_id, now):
    names = bundle["features"]
    data = all_df[names].dropna(how="all")
    recent = data.iloc[-RECENT_HOURS:]
    med = recent.median().fillna(0.0)
    recent = recent.fillna(med)
    bg = recent.sample(min(N_BG, len(recent)), random_state=0)
    sample = recent.sample(min(N_SHAP, len(recent)), random_state=1)
    newest = data.iloc[[-1]].fillna(med)
    f = _predict_fn(bundle)
    col = {t: i for i, t in enumerate(bundle["targets"])}
    rows = []

    # ---- SHAP (model-agnostic permutation explainer, all targets in one pass)
    import shap
    explainer = shap.Explainer(f, shap.maskers.Independent(bg.values, max_samples=len(bg)), algorithm="permutation")
    values = np.asarray(explainer(sample.values, max_evals=2 * len(names) + 1).values)
    if values.ndim == 2:
        values = values[:, :, None]
    for m in metrics:
        imp = np.abs(values[:, :, col[m]]).mean(axis=0)
        for k in np.argsort(imp)[::-1][:TOP_SHAP]:
            rows.append(dict(time=now, method="shap", metric=m, feature=names[k], value=float(imp[k]),
                             note="mean |impact| on the predicted 24 h change", run_id=run_id))
    print(f"  SHAP done for {metrics}")

    # ---- LIME (one explanation of the newest forecast per metric)
    from lime.lime_tabular import LimeTabularExplainer
    lime = LimeTabularExplainer(bg.values, feature_names=names, mode="regression",
                                discretize_continuous=False, random_state=0)
    x = newest.values[0]
    for m in metrics:
        j = col[m]
        exp = lime.explain_instance(x, lambda X, j=j: f(X)[:, j], num_features=TOP_LIME, num_samples=LIME_SAMPLES)
        for k, w in next(iter(exp.local_exp.values())):
            rows.append(dict(time=now, method="lime", metric=m, feature=names[k], value=float(w),
                             note=f"newest value {x[k]:.2f}", run_id=run_id))
    print(f"  LIME done for {metrics}")
    return rows


def main():
    feats = store.read_table("weather_features")
    if feats is None:
        raise SystemExit("weather_features is empty. Run the backfill / hourly pipeline first.")
    all_df = feats.sort_index().asfreq("h")
    champs = registry.load_champions()
    if not champs:
        raise SystemExit("No champion models yet. Run: python -m src.train")

    groups = {}
    for m in METRICS:
        c = champs.get(m)
        if c and c.get("family") in ("ridge", "random_forest") and c.get("beats_naive", True):
            groups.setdefault((c["version"], c["file"]), []).append(m)
        else:
            print(f"{m}: not explained (champion is {c.get('family') if c else 'missing'} / does not beat naive)")

    run_id, now, rows = uuid.uuid4().hex[:8], pd.Timestamp.now("UTC"), []
    for (version, file), metrics in groups.items():
        print(f"Explaining {file} ({version}) for {metrics} ...")
        try:
            rows += explain_bundle(registry.load_bundle(version, file), metrics, all_df, run_id, now)
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
    if not rows:
        raise SystemExit("Nothing was explained.")
    store.append_rows("explanations", rows)
    print(f"DONE: {len(rows)} explanation rows saved.")


if __name__ == "__main__":
    main()