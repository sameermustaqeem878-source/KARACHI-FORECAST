"""Storage layer. Same functions for both backends:

  STORE_BACKEND=local       (default) -> CSV files in ./data_store/   (works with no internet)
  STORE_BACKEND=hopsworks   -> Hopsworks Feature Store feature groups

Two kinds of tables:
  * time tables (raw_observations, weather_features, forecasts): one row per `time`, upserted by it
  * log tables (forecast_ledger, agent_call_log, failure_log, drift_log, alerts, weather_reports,
    agent_activity, champions): append-only, every row gets a unique event_id
"""
import os
import time
import uuid
from pathlib import Path

import pandas as pd

BACKEND = os.getenv("STORE_BACKEND", "local")
DATA_DIR = Path(os.getenv("DATA_DIR", "data_store"))

# fixed columns of every log table (Hopsworks needs the same schema on every insert)
# name -> (string columns, numeric columns)
SCHEMAS = {
    "forecast_ledger": (["kind", "payload", "metric", "target_time", "model_family", "model_version", "run_id"],
                        ["forecast"]),
    "agent_call_log": (["agent", "model", "prompt", "response", "status", "run_id"], ["latency_ms", "attempt"]),
    "failure_log": (["agent", "model", "error", "prompt", "run_id"], ["latency_ms"]),
    "drift_log": (["metric", "drift_type", "action", "run_id"], ["score", "threshold"]),
    "alerts": (["event", "alert_group", "level", "label", "metric", "window_start", "window_end", "audience",
                "text", "generated_by", "run_id"], ["peak", "threshold"]),
    "weather_reports": (["headline", "body", "generated_by", "trigger_type", "facts", "for_date", "run_id"], []),
    "agent_activity": (["agent", "decision", "detail", "run_id"], []),
    "champions": (["payload", "run_id"], []),
    "explanations": (["method", "metric", "feature", "note", "run_id"], ["value"]),
}
LOG_TABLES = set(SCHEMAS)

TEXT_COLUMNS = {"run_id": str, "issued_at": str, "data_until": str, "models": str}

# feature group version per table (bump a version to start a table again with a new schema)
VERSIONS = {"forecasts": 2}

_project = None
_fgs = {}


def project():
    global _project
    if _project is None:
        import hopsworks
        from src import config
        _project = hopsworks.login(api_key_value=config.HOPSWORKS_API_KEY, project=config.HOPSWORKS_PROJECT)
    return _project


def _fg(name):
    if name not in _fgs:
        pk = ["event_id"] if name in LOG_TABLES else ["time"]
        fs = project().get_feature_store()
        kw = dict(name=name, version=VERSIONS.get(name, 1), primary_key=pk, event_time="time", description=name)
        try:        # HUDI = upsert by primary key, works with the plain Python client
            _fgs[name] = fs.get_or_create_feature_group(time_travel_format="HUDI", **kw)
        except Exception as e:
            print(f"HUDI format not usable ({type(e).__name__}: {str(e)[:120]}); using the Hopsworks default")
            _fgs[name] = fs.get_or_create_feature_group(**kw)
    return _fgs[name]


def _read_fg(name, tries=3):
    """Read a feature group; retry transient Hopsworks timeouts, but not 'table is simply empty' errors."""
    last = None
    for i in range(tries):
        try:
            return _fg(name).read()
        except Exception as e:
            last = e
            msg = str(e)
            if "No hudi properties" in msg or "no data has been written" in msg or "Could not find feature group" in msg:
                break
            time.sleep(5 * (i + 1))
    raise last


def _utc_naive(series):
    return pd.to_datetime(series, utc=True).dt.tz_localize(None)


def _conform(name, df):
    """Make a log DataFrame match the fixed schema (all columns present, right types)."""
    strs, nums = SCHEMAS[name]
    for c in strs:
        df[c] = df[c].fillna("").astype(str).astype(object) if c in df.columns else ""
    for c in nums:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else float("nan")
        df[c] = df[c].astype("float64")
    return df[["event_id", "time"] + strs + nums]


# ------------------------------------------------------------------ time tables
def read_table(name):
    """Return the whole table as a DataFrame indexed by time, or None if it doesn't exist yet."""
    if BACKEND == "hopsworks":
        try:
            df = _read_fg(name)
        except Exception as e:
            print(f"NOTE: table {name} not readable yet ({type(e).__name__})")
            return None
        if df is None or df.empty:
            return None
        df["time"] = _utc_naive(df["time"])
        return df.drop_duplicates("time", keep="last").set_index("time").sort_index()
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        return None
    # ids such as "916687e7" would be read as numbers (scientific notation), so keep text columns as text
    return pd.read_csv(path, index_col="time", parse_dates=["time"], dtype=TEXT_COLUMNS).sort_index()


def _hopsworks_types(df):
    """Hopsworks fixes column types at creation (int -> bigint, float -> double); pandas on another
    machine can produce int32/float32 (e.g. DatetimeIndex.hour), which Hopsworks then rejects."""
    for c in df.columns:
        if pd.api.types.is_bool_dtype(df[c]):
            continue
        if pd.api.types.is_integer_dtype(df[c]):
            df[c] = df[c].astype("int64")
        elif pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].astype("float64")
    return df


def upsert(name, df):
    """Insert rows; rows with an existing `time` are updated (new non-null values win)."""
    if df is None or df.empty:
        return
    df = df.copy()
    df.index.name = "time"
    if BACKEND == "hopsworks":
        _fg(name).insert(_hopsworks_types(df.reset_index()))   # Hopsworks upserts on the primary key
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    old = read_table(name)
    merged = df if old is None else df.combine_first(old)
    merged.sort_index().to_csv(DATA_DIR / f"{name}.csv")


# ------------------------------------------------------------------ log tables
def append_rows(name, rows):
    """rows: list of dicts, each with a `time` value (UTC). Adds a unique event_id to every row."""
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["time"] = _utc_naive(df["time"])
    df.insert(0, "event_id", [uuid.uuid4().hex for _ in range(len(df))])
    if BACKEND == "hopsworks":
        _fg(name).insert(_conform(name, df))
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.csv"
    if path.exists():
        df = pd.concat([pd.read_csv(path, dtype=TEXT_COLUMNS), df], ignore_index=True)
    df.to_csv(path, index=False)


def read_rows(name):
    """Return a log table (sorted by time, plain integer index), or None if it doesn't exist yet."""
    if BACKEND == "hopsworks":
        try:
            df = _read_fg(name)
        except Exception as e:
            print(f"NOTE: table {name} not readable yet ({type(e).__name__})")
            return None
        if df is None or df.empty:
            return None
        df["time"] = _utc_naive(df["time"])
        return df.sort_values("time").reset_index(drop=True)
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["time"], dtype=TEXT_COLUMNS).sort_values("time").reset_index(drop=True)