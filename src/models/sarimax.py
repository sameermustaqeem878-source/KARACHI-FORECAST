"""Statistical family: SARIMAX with a daily (24 h) seasonal cycle, one model per metric.

Validation: the model is fitted once on the training period. For every `stride`-th validation
row t, the fitted parameters are applied to the last 30 days up to t (smooth) and a 24-step
forecast is made; its last value is the prediction for t+24 (same target as the other models and
the same code path as forecast_next24, which the Forecast Agent uses).
"""
import numpy as np
import pandas as pd

ORDER = (1, 0, 1)
SEASONAL_ORDER = (1, 0, 1, 24)
TRAIN_HOURS = 24 * 30          # fit on the last 30 days of training data (keeps it fast)
HORIZON = 24


def _series(all_df, metric):
    return all_df[metric].asfreq("h").ffill().bfill()


def _model(series):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    return SARIMAX(series, order=ORDER, seasonal_order=SEASONAL_ORDER, trend="c",
                   enforce_stationarity=False, enforce_invertibility=False)


def fit_and_rolling(all_df, train_rows, val_rows, metric, stride=3):
    """Returns (bundle, predictions) where predictions is a Series over val_rows
    (NaN except every `stride`-th row)."""
    s = _series(all_df, metric)
    fit_end = train_rows[-1]
    res = _model(s.loc[:fit_end].iloc[-TRAIN_HOURS:]).fit(disp=False, maxiter=50)

    preds = pd.Series(np.nan, index=val_rows)
    for t in val_rows[::stride]:
        window = s.loc[:t].iloc[-TRAIN_HOURS:]
        if len(window) < TRAIN_HOURS // 2:
            continue
        try:
            preds[t] = float(_model(window).smooth(res.params).forecast(HORIZON).iloc[-1])
        except Exception:
            continue        # one bad window must not lose the whole metric

    bundle = {"family": "sarimax", "metric": metric, "params": np.asarray(res.params),
              "order": ORDER, "seasonal_order": SEASONAL_ORDER}
    return bundle, preds


def forecast_next24(bundle, all_df):
    """Forecast for now+1h ... now+24h (used by the Forecast Agent)."""
    s = _series(all_df, bundle["metric"]).iloc[-TRAIN_HOURS:]
    res = _model(s).smooth(bundle["params"])
    return res.forecast(HORIZON)