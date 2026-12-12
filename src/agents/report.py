"""Print the drift numbers per feature so you can see WHY drift was flagged.
Run: python -m src.drift_report"""
import pandas as pd

from src import store
from src.agents import drift

df = store.read_table("weather_features").asfreq("h")
live = df.iloc[-drift.LIVE_DAYS * 24:]
ref = df.loc[live.index[0] - pd.Timedelta(days=drift.REF_DAYS): live.index[0] - pd.Timedelta(hours=1)]
print(f"reference: {ref.index.min()} -> {ref.index.max()} ({len(ref)} rows) | live: {live.index.min()} -> {live.index.max()} ({len(live)} rows)\n")
rows = []
for f in drift.DATA_FEATURES:
    rows.append({"feature": f, "ref_mean": ref[f].mean(), "ref_std": ref[f].std(), "live_mean": live[f].mean(),
                 "live_std": live[f].std(), "psi": drift.psi(ref[f], live[f]), "ks": drift.ks_stat(ref[f], live[f])})
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("\nPSI > 0.25 counts as drift.")