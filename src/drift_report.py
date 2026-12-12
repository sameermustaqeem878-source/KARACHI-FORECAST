"""Print the drift numbers per feature so you can see WHY drift was flagged.
Run: python -m src.drift_report"""
import pandas as pd

from src import registry, store
from src.agents import drift

df = store.read_table("weather_features").asfreq("h")
champs = registry.load_champions()
ends = [pd.Timestamp(c["train_end"]) for c in champs.values() if c.get("train_end")]
ref_end = max(ends)
ref = df.loc[ref_end - pd.Timedelta(days=drift.REF_DAYS):ref_end]
live = df.iloc[-drift.LIVE_DAYS * 24:]
print(f"reference: {ref.index.min()} -> {ref.index.max()} ({len(ref)} rows) | live: {live.index.min()} -> {live.index.max()} ({len(live)} rows)\n")
rows = []
for f in drift.DATA_FEATURES:
    rows.append({"feature": f, "ref_mean": ref[f].mean(), "ref_std": ref[f].std(), "live_mean": live[f].mean(),
                 "live_std": live[f].std(), "psi": drift.psi(ref[f], live[f]), "ks": drift.ks_stat(ref[f], live[f])})
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("\nPSI > 0.25 counts as drift. Same season last year (same 14 days, 1 year earlier):")
ly = df.loc[live.index.min() - pd.Timedelta(days=365): live.index.max() - pd.Timedelta(days=365)]
print(pd.DataFrame([{"feature": f, "mean_last_year": ly[f].mean(), "mean_now": live[f].mean()} for f in drift.DATA_FEATURES]).round(2).to_string(index=False))