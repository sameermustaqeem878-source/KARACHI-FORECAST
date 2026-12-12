"""Classical ML family: Ridge and Random Forest (multi-output, one model for all targets),
plus a Random Forest classifier for rain / no rain.

The models predict the CHANGE over the next 24 h (target - current value) and the current value
is added back. This starts every model from the naive forecast ("same as 24 h before the target
time") and only lets it learn corrections. It also handles level shifts (e.g. the season getting
cooler), which tree models cannot extrapolate when predicting absolute values.
"""
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def feature_columns(df):
    return [c for c in df.columns if not c.startswith("target_")]


def fit_family(family, train, targets):
    feats = feature_columns(train)
    if family == "ridge":
        reg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
    elif family == "random_forest":
        reg = make_pipeline(SimpleImputer(strategy="median"),
                            RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                                  max_features=0.5, n_jobs=-1, random_state=0))
    else:
        raise ValueError(family)
    # targets = change over 24 h, standardised so that AQI (~100) does not dominate wind_sin (~1)
    delta = pd.DataFrame({t: train[f"target_{t}"] - train[t] for t in targets})
    model = TransformedTargetRegressor(regressor=reg, transformer=StandardScaler())
    model.fit(train[feats], delta)
    return {"family": family, "model": model, "features": feats, "targets": list(targets),
            "mode": "delta"}


def predict_bundle(bundle, all_df, rows):
    """Predict the 24 h-ahead VALUE for `rows` (index labels of all_df). Returns DataFrame[targets].
    Bundles without mode='delta' are older models that predicted the value directly."""
    X = all_df.loc[rows, bundle["features"]]
    pred = bundle["model"].predict(X)
    if bundle.get("mode") == "delta":
        pred = pred + all_df.loc[rows, bundle["targets"]].values
    return pd.DataFrame(pred, index=rows, columns=bundle["targets"])


# ---------------------------------------------------------------- rain probability
def fit_rain(train):
    feats = feature_columns(train)
    y = train["target_rain"].dropna().astype(int)
    if y.nunique() < 2:   # e.g. a completely dry period: fall back to the constant rate
        return {"family": "rain_rf", "constant": float(y.mean()), "features": feats}
    clf = make_pipeline(SimpleImputer(strategy="median"),
                        RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                               class_weight="balanced_subsample",
                                               n_jobs=-1, random_state=0))
    clf.fit(train.loc[y.index, feats], y)
    return {"family": "rain_rf", "model": clf, "features": feats}


def predict_rain(bundle, all_df, rows):
    if "constant" in bundle:
        return pd.Series(bundle["constant"], index=rows)
    p = bundle["model"].predict_proba(all_df.loc[rows, bundle["features"]])[:, 1]
    return pd.Series(p, index=rows)