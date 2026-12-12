"""Metrics, time-based split and the model comparison table."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def scores(y_true, y_pred):
    """RMSE, MAE and R2 on the rows where both values are finite."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    if ok.sum() < 2:
        return {"rmse": np.nan, "mae": np.nan, "r2": np.nan, "n": int(ok.sum())}
    yt, yp = y_true[ok], y_pred[ok]
    return {"rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "mae": float(mean_absolute_error(yt, yp)),
            "r2": float(r2_score(yt, yp)),
            "n": int(ok.sum())}


def time_split(df, val_days=42, gap=24):
    """Chronological split: validation = the last `val_days` days, training = everything before.
    The last `gap` hours before validation are dropped from training, because their 24 h-ahead
    targets would fall inside the validation period (label leakage).
    A FIXED trailing window (not a fraction) means a model trained earlier never saw today's
    validation rows, which is what makes champion-vs-challenger comparisons fair."""
    cut = df.index.max() - pd.Timedelta(days=val_days)
    train = df[df.index < cut - pd.Timedelta(hours=gap)]
    val = df[df.index >= cut]
    return train, val


def compare(val, preds, targets):
    """val: validation rows (with target_<t> columns). preds: {model_name: DataFrame[targets]}.
    For each metric, every model is scored on the SAME rows (where all models have a prediction).
    Needs a model called 'naive' (value 24 h before the target time = the current value)."""
    rows = []
    for t in targets:
        y = val[f"target_{t}"]
        avail = [m for m, p in preds.items() if t in p.columns and p[t].notna().any()]
        mask = y.notna()
        for m in avail:
            mask &= preds[m][t].notna()
        for m in avail:
            rows.append({"metric": t, "model": m, **scores(y[mask], preds[m][t][mask])})
    tbl = pd.DataFrame(rows)
    naive = tbl[tbl["model"] == "naive"].set_index("metric")["rmse"]
    base = tbl["metric"].map(naive).where(lambda s: s > 1e-9)      # perfect baseline -> skill undefined
    tbl["skill_vs_naive"] = 1 - tbl["rmse"] / base
    return tbl


def skill(new_rmse, naive_rmse):
    """1 - new/naive. NaN when the naive baseline is (almost) perfect."""
    return float("nan") if naive_rmse is None or naive_rmse <= 1e-9 else float(1 - new_rmse / naive_rmse)