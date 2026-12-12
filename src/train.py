"""Training pipeline.

  1. read weather_features, keep rows that have a target (24 h ahead)
  2. chronological split: validation = the last 42 days, training = everything before
  3. train: naive baseline, Ridge, Random Forest, LSTM, SARIMAX (+ rain classifier)
  4. compare every model on the validation set (RMSE, MAE, R2) against the naive baseline
  5. model registry: a metric's champion is replaced ONLY if the new model scores better.
     The champion is re-scored only on validation rows it has never seen (after its own train_end),
     otherwise the comparison would be unfair (the champion may have trained on those rows).

Run:   python -m src.train                      (all families)
       python -m src.train --skip-sarimax --skip-lstm      (fast)
"""
import argparse
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from src import config, registry, store
from src.evaluate import compare, scores, skill, time_split
from src.features import RAIN_MM
from src.models import classical

NUMERIC_TARGETS = config.METRICS + ["wind_sin", "wind_cos"]
SARIMAX_TARGETS = config.METRICS
ML_FAMILIES = ["ridge", "random_forest"]
MIN_ROWS = 400
VAL_DAYS = 42                   # fixed trailing validation window
MIN_IMPROVEMENT = 0.01          # a new model must be >= 1% better than the champion to replace it
MIN_FAIR_ROWS = 168             # at least a week of rows the champion has never seen
REPORT_DIR = store.DATA_DIR / "reports"


def _predict(bundle, all_df, rows):
    if bundle["family"] == "lstm":
        from src.models import lstm
        return lstm.predict_bundle(bundle, all_df, rows)
    return classical.predict_bundle(bundle, all_df, rows)


def load_data():
    feats = store.read_table("weather_features")
    if feats is None:
        raise SystemExit("weather_features is empty. Run: python -m src.backfill")
    feats = feats.asfreq("h")                      # strict hourly grid
    labelled = feats.dropna(subset=[f"target_{t}" for t in NUMERIC_TARGETS])
    return feats, labelled


def run_rain(train, val, all_df):
    bundle = classical.fit_rain(train)
    p = classical.predict_rain(bundle, all_df, val.index)
    y = val["target_rain"].astype(int)
    base = (val["precipitation"] >= RAIN_MM).astype(float)
    res = {"brier": float(brier_score_loss(y, p)),
           "brier_naive": float(brier_score_loss(y, base)),
           "roc_auc": float(roc_auc_score(y, p)) if y.nunique() > 1 else None,
           "rain_rate_val": float(y.mean())}
    return bundle, res


def _unseen(index, cur):
    """Boolean mask: rows after the champion's training data (+24 h label gap)."""
    cutoff = pd.Timestamp(cur["train_end"]) + pd.Timedelta(hours=24)
    return pd.Series(index > cutoff, index=index)


def run(skip_sarimax=False, skip_lstm=False, stride=6):
    all_df, labelled = load_data()
    if len(labelled) < MIN_ROWS:
        raise SystemExit(f"Only {len(labelled)} labelled rows, need >= {MIN_ROWS}. Run the backfill first.")
    span_days = (labelled.index.max() - labelled.index.min()).days
    val_days = min(VAL_DAYS, max(7, int(span_days * 0.25)))     # small datasets: 25% at most
    train, val = time_split(labelled, val_days=val_days)
    if len(train) < MIN_ROWS or len(val) < MIN_FAIR_ROWS:
        raise SystemExit(f"Not enough data after the split (train {len(train)}, validation {len(val)}).")
    train_end = train.index.max()
    print(f"Rows: train {len(train)} ({train.index.min()} to {train_end}) | "
          f"validation {len(val)} ({val.index.min()} to {val.index.max()}, last {val_days} days)")

    bundles, preds, failures, decisions = {}, {}, [], []
    preds["naive"] = pd.DataFrame({t: val[t] for t in NUMERIC_TARGETS})   # value 24 h before target time

    def attempt(name, fn):
        t0 = time.time()
        try:
            fn()
            print(f"  {name}: done in {time.time() - t0:.0f}s")
        except Exception as e:
            failures.append({"model": name, "error": f"{type(e).__name__}: {e}"})
            print(f"  {name}: SKIPPED -> {type(e).__name__}: {e}")

    def fit_ml(fam):
        b = classical.fit_family(fam, train, NUMERIC_TARGETS)
        bundles[fam] = b
        preds[fam] = classical.predict_bundle(b, all_df, val.index)

    for fam in ML_FAMILIES:
        attempt(fam, lambda fam=fam: fit_ml(fam))

    if not skip_lstm:
        def fit_lstm_family():
            from src.models import lstm
            b = lstm.fit_lstm(all_df, train.index, NUMERIC_TARGETS)
            bundles["lstm"] = b
            preds["lstm"] = lstm.predict_bundle(b, all_df, val.index)
        attempt("lstm", fit_lstm_family)

    if not skip_sarimax:
        sp = pd.DataFrame(np.nan, index=val.index, columns=SARIMAX_TARGETS)

        def fit_sarimax_metric(m):
            from src.models import sarimax
            b, p = sarimax.fit_and_rolling(all_df, train.index, val.index, m, stride)
            bundles[f"sarimax_{m}"] = b
            sp[m] = p
        for m in SARIMAX_TARGETS:
            attempt(f"sarimax[{m}]", lambda m=m: fit_sarimax_metric(m))
        if sp.notna().any().any():
            preds["sarimax"] = sp

    # ---------------------------------------------------------------- comparison
    tbl = compare(val, preds, NUMERIC_TARGETS)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tbl.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    print("\nValidation RMSE per metric (lower is better; 'naive' = value 24 h before target time):")
    print(tbl.pivot(index="metric", columns="model", values="rmse").round(3).to_string())
    print("\nSkill vs naive (1 - RMSE/RMSE_naive; > 0 means better than naive):")
    print(tbl[tbl["model"] != "naive"].pivot(index="metric", columns="model",
                                              values="skill_vs_naive").round(3).to_string())

    # ---------------------------------------------------------------- rain classifier
    rain_bundle, rain_res = run_rain(train, val, all_df)
    print("\nRain classifier (Brier: lower is better):", {k: (round(v, 4) if v is not None else None)
                                                            for k, v in rain_res.items()})

    # ---------------------------------------------------------------- registry: promote only if better
    champs = registry.load_champions()
    version = registry.new_version()
    promoted = []
    now_iso = datetime.now(timezone.utc).isoformat()

    def rmse_on(rows, y, p):
        return scores(y[rows], p[rows])["rmse"]

    for t in NUMERIC_TARGETS:
        cand = tbl[(tbl["metric"] == t) & (tbl["model"] != "naive")].sort_values("rmse")
        if cand.empty:
            continue
        fam = cand.iloc[0]["model"]
        y = val[f"target_{t}"]
        new_pred = preds[fam][t]
        rows = y.notna() & new_pred.notna()
        new_rmse = rmse_on(rows, y, new_pred)
        naive_rmse = rmse_on(rows, y, preds["naive"][t])
        file = f"sarimax_{t}" if fam == "sarimax" else fam

        cur = champs.get(t)
        cur_cmp = new_cmp = None
        if cur is None:
            better, how = True, "no champion yet"
        elif "train_end" not in cur:
            better, how = True, "legacy champion without train_end (cannot be re-scored fairly)"
        else:
            fair = rows & _unseen(rows.index, cur)
            if int(fair.sum()) < MIN_FAIR_ROWS:
                better, how = False, f"only {int(fair.sum())} validation rows are unseen by the champion"
            else:
                new_cmp = rmse_on(fair, y, new_pred)
                if cur["family"] in ("ridge", "random_forest", "lstm"):
                    try:
                        cur_pred = _predict(registry.load_bundle(cur["version"], cur["file"]),
                                            all_df, val.index)[t]
                        cur_cmp = rmse_on(fair & cur_pred.notna(), y, cur_pred)
                        how = f"champion re-scored on {int(fair.sum())} rows it has never seen"
                    except Exception as e:
                        cur_cmp, how = cur["rmse"], f"stored score (re-score failed: {type(e).__name__})"
                else:
                    cur_cmp, how = cur["rmse"], "stored score (SARIMAX cannot be re-scored cheaply)"
                better = new_cmp < cur_cmp * (1 - MIN_IMPROVEMENT)

        decisions.append({"metric": t, "candidate": fam,
                          "new_rmse": round(float(new_cmp if new_cmp is not None else new_rmse), 4),
                          "naive_rmse": round(naive_rmse, 4),
                          "champion": None if cur is None else cur["family"],
                          "champion_rmse": None if cur_cmp is None else round(float(cur_cmp), 4),
                          "decision": "promoted" if better else "kept_champion", "basis": how})
        if better:
            row = cand.iloc[0]
            champs[t] = {"version": version, "family": fam, "file": file, "rmse": float(new_rmse),
                         "mae": float(row["mae"]), "r2": float(row["r2"]),
                         "naive_rmse": float(naive_rmse), "skill_vs_naive": skill(new_rmse, naive_rmse),
                         "beats_naive": bool(new_rmse < naive_rmse),
                         "train_end": train_end.isoformat(), "val_start": val.index.min().isoformat(),
                         "trained_at": now_iso, "val_rows": int(rows.sum())}
            promoted.append((t, file))

    # rain
    cur = champs.get("rain")
    yr = val["target_rain"].astype(int)
    new_p = classical.predict_rain(rain_bundle, all_df, val.index)
    rain_cmp = cur_brier = None
    if cur is None:
        rain_better, how = True, "no champion yet"
    elif "train_end" not in cur:
        rain_better, how = True, "legacy champion without train_end (cannot be re-scored fairly)"
    else:
        fair = _unseen(val.index, cur)
        if int(fair.sum()) < MIN_FAIR_ROWS:
            rain_better, how = False, f"only {int(fair.sum())} validation rows are unseen by the champion"
        else:
            cb = registry.load_bundle(cur["version"], cur["file"])
            cur_p = classical.predict_rain(cb, all_df, val.index)
            rain_cmp = float(brier_score_loss(yr[fair], new_p[fair]))
            cur_brier = float(brier_score_loss(yr[fair], cur_p[fair]))
            rain_better = rain_cmp < cur_brier * (1 - MIN_IMPROVEMENT)
            how = f"champion re-scored on {int(fair.sum())} rows it has never seen"
    decisions.append({"metric": "rain", "candidate": "rain_rf",
                      "new_brier": round(rain_cmp if rain_cmp is not None else rain_res["brier"], 5),
                      "champion_brier": None if cur_brier is None else round(cur_brier, 5),
                      "decision": "promoted" if rain_better else "kept_champion", "basis": how})
    if rain_better:
        champs["rain"] = {"version": version, "family": "rain_rf", "file": "rain_rf", **rain_res,
                          "train_end": train_end.isoformat(), "val_start": val.index.min().isoformat(),
                          "trained_at": now_iso}
        promoted.append(("rain", "rain_rf"))

    if promoted:                                     # save bundles + champion table
        for name, b in {**bundles, "rain_rf": rain_bundle}.items():
            registry.save_bundle(version, name, b)
        registry.save_champions(champs)

    print("\nRegistry decisions:")
    for d in decisions:
        print("  ", json.dumps(d))
    print(f"\nPromoted {len(promoted)} model(s) in version {version}." if promoted
          else "\nNo model promoted: current champions are still the best.")

    (REPORT_DIR / "last_training.json").write_text(json.dumps(
        {"version": version, "trained_at": now_iso, "train_end": train_end.isoformat(),
         "train_rows": len(train), "val_rows": len(val), "val_days": val_days,
         "decisions": decisions, "failures": failures, "rain": rain_res}, indent=2, default=float))
    return tbl, decisions


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sarimax", action="store_true")
    ap.add_argument("--skip-lstm", action="store_true")
    ap.add_argument("--stride", type=int, default=6, help="SARIMAX: evaluate every N-th validation row")
    a = ap.parse_args()
    run(skip_sarimax=a.skip_sarimax, skip_lstm=a.skip_lstm, stride=a.stride)