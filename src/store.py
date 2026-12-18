"""Storage layer. Same functions for both backends:

  STORE_BACKEND=local       (default) -> CSV files in ./data_store/   (works with no internet)
  STORE_BACKEND=hopsworks   -> Hopsworks Feature Store feature groups

Two kinds of tables:
  * time tables (raw_observations, weather_features, forecasts): one row per `time`, upserted by it
  * log tables (forecast_ledger, agent_call_log, failure_log, drift_log, alerts, weather_reports,
    agent_activity, explanations, champions): append-only, every row gets a unique event_id

Hopsworks starts one Spark job for EVERY insert, and the free project only has 6 CPU cores, so too many
inserts make jobs fail with "exceeded quota". Therefore on Hopsworks:
  * all log tables except `champions` live in ONE feature group (kf_logs, column table_name tells them apart)
  * one run writes all its logs with ONE insert (append_many)
  * every insert waits until its job has finished (KF_WAIT_JOBS=0 switches that off)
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

# log tables that share one physical feature group on Hopsworks
POOL = "kf_logs"
POOLED = sorted(LOG_TABLES - {"champions"})
_POOL_STR = sorted({c for t in POOLED for c in SCHEMAS[t][0]} | {"table_name"})
_POOL_NUM = sorted({c for t in POOLED for c in SCHEMAS[t][1]})
assert not set(_POOL_STR) & set(_POOL_NUM), "a column is text in one log table and numeric in another"

WAIT_FOR_JOBS = os.getenv("KF_WAIT_JOBS", "1") == "1"
POOL_CACHE_SECONDS = 60

TEXT_COLUMNS = {"run_id": str, "issued_at": str, "data_until": str, "models": str}

# feature group version per table (bump a version to start a table again with a new schema)
VERSIONS = {"forecasts": 3, "weather_features": 2, "raw_observations": 3}

# Hudi needs a NUMBER as precombine key. By default it is the first primary key (`time`, a timestamp), and
# every UPDATE of an existing hour then crashed the Spark job (ClassCastException: Instant -> Long).
# So the time tables get a `ts` column (epoch seconds) that is used as precombine key (hidden when reading).
TIME_TABLES = {"raw_observations", "weather_features", "forecasts"}

# fixed columns of raw_observations: the backfill and the hourly run see different sources and
# number types, but Hopsworks needs the same schema on every insert
RAW_NUMERIC = """temp_ow humidity_ow pressure_ow wind_speed_ow wind_dir_ow precip_ow
    pm2_5_ow pm10_ow o3_ow no2_ow
    aqi_aqicn pm2_5_aqicn pm10_aqicn o3_aqicn no2_aqicn
    temp_om humidity_om precip_om wind_speed_om wind_dir_om uv_om pressure_om aqi_om pm2_5_om pm10_om
    temperature humidity wind_speed wind_direction pressure precipitation uv_index
    pm2_5 pm10 o3 no2 aqi""".split()

_project = None
_fgs = {}
_pool_cache = {"t": 0.0, "df": None}


def project():
    global _project
    if _project is None:
        import hopsworks
        from src import config
        _project = hopsworks.login(api_key_value=config.HOPSWORKS_API_KEY, project=config.HOPSWORKS_PROJECT)
    return _project


def _no_statistics(fg):
    """Hopsworks starts an extra `<table>_compute_stats` Spark job after every insert. We do not use those
    statistics, and the job overlaps with the next insert, so with only 6 CPU cores the next job can fail."""
    try:
        cfg = fg.statistics_config
        if getattr(cfg, "enabled", True):
            fg.statistics_config = {"enabled": False, "histograms": False, "correlations": False}
            fg.update_statistics_config()
    except Exception as e:
        print(f"NOTE: could not switch statistics off for {getattr(fg, 'name', '?')}: {type(e).__name__}")


def _fg(name):
    if name not in _fgs:
        pk = ["event_id"] if (name in LOG_TABLES or name == POOL) else ["time"]
        fs = project().get_feature_store()
        kw = dict(name=name, version=VERSIONS.get(name, 1), primary_key=pk, event_time="time", description=name)
        if name in TIME_TABLES:
            kw["hudi_precombine_key"] = "ts"
        try:        # HUDI = upsert by primary key, works with the plain Python client
            fg = fs.get_or_create_feature_group(time_travel_format="HUDI", **kw)
        except Exception as e:
            print(f"HUDI format not usable ({type(e).__name__}: {str(e)[:120]}); using the Hopsworks default")
            fg = fs.get_or_create_feature_group(**kw)
        _no_statistics(fg)
        _fgs[name] = fg
    return _fgs[name]


def _insert(fg, df):
    """Insert and (by default) wait for the materialization job, so that jobs run one after another.
    * job failed inside Hopsworks: the data is already queued there, so warn and carry on
    * Kafka timeout (network hiccup before anything was sent): retry, finally insert without waiting"""
    if WAIT_FOR_JOBS:
        for attempt in range(3):
            try:
                fg.insert(df, wait=True)
                return
            except TypeError:       # older hsfs without the `wait` argument
                break
            except Exception as e:
                if type(e).__name__ == "JobExecutionException":
                    print(f"WARNING: materialization job of {fg.name} failed ({e}); data is queued, carrying on")
                    return
                if "KafkaException" in type(e).__name__ or "TIMED_OUT" in str(e):
                    print(f"WARNING: Kafka timeout while inserting into {fg.name} (try {attempt + 1}/3)")
                    time.sleep(10)
                    continue
                raise
    fg.insert(df)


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


def _conform_raw(df):
    """All raw_observations columns, numbers as double (missing sources stay empty)."""
    out = pd.DataFrame(index=df.index)
    for c in RAW_NUMERIC:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("float64") if c in df.columns else float("nan")
    out["aqi_source"] = df["aqi_source"].fillna("").astype(str).astype(object) if "aqi_source" in df.columns else ""
    return out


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
        df = df.drop(columns=["ts"], errors="ignore")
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
        if name == "raw_observations":
            df = _conform_raw(df)
        flat = df.reset_index()
        flat["ts"] = (flat["time"] - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")   # precombine key
        _insert(_fg(name), _hopsworks_types(flat))   # Hopsworks upserts on the primary key
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    old = read_table(name)
    merged = df if old is None else df.combine_first(old)
    merged.sort_index().to_csv(DATA_DIR / f"{name}.csv")


# ------------------------------------------------------------------ log tables
def _prepare(rows):
    df = pd.DataFrame(rows)
    df["time"] = _utc_naive(df["time"])
    df.insert(0, "event_id", [uuid.uuid4().hex for _ in range(len(df))])
    return df


def _pool_frame(parts):
    """Rows of several log tables -> one frame with the columns of the pooled feature group."""
    df = pd.concat(parts, ignore_index=True)
    for c in _POOL_STR:
        df[c] = df[c].fillna("").astype(str).astype(object) if c in df.columns else ""
    for c in _POOL_NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else float("nan")
        df[c] = df[c].astype("float64")
    return df[["event_id", "time"] + _POOL_STR + _POOL_NUM]


def append_many(buffers):
    """buffers: {table name: [row dicts]}. On Hopsworks all pooled tables go in ONE insert."""
    buffers = {n: r for n, r in buffers.items() if r}
    if not buffers:
        return
    if BACKEND != "hopsworks":
        for n, r in buffers.items():
            append_rows(n, r)
        return
    parts = []
    for n, rows in buffers.items():
        if n in POOLED:
            df = _conform(n, _prepare(rows))
            df["table_name"] = n
            parts.append(df)
        else:
            _insert(_fg(n), _conform(n, _prepare(rows)))
    if parts:
        _insert(_fg(POOL), _pool_frame(parts))
        _pool_cache["df"] = None


def append_rows(name, rows):
    """rows: list of dicts, each with a `time` value (UTC). Adds a unique event_id to every row."""
    if not rows:
        return
    if BACKEND == "hopsworks":
        return append_many({name: rows})
    df = _prepare(rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.csv"
    if path.exists():
        df = pd.concat([pd.read_csv(path, dtype=TEXT_COLUMNS), df], ignore_index=True)
    df.to_csv(path, index=False)


def _read_pool():
    """The pooled log feature group, cached for a minute (one read serves several tables)."""
    if _pool_cache["df"] is None or time.time() - _pool_cache["t"] > POOL_CACHE_SECONDS:
        df = _read_fg(POOL)
        _pool_cache["df"], _pool_cache["t"] = df, time.time()
    return _pool_cache["df"]


def read_rows(name):
    """Return a log table (sorted by time, plain integer index), or None if it doesn't exist yet."""
    if BACKEND == "hopsworks":
        try:
            df = _read_pool() if name in POOLED else _read_fg(name)
        except Exception as e:
            print(f"NOTE: table {name} not readable yet ({type(e).__name__})")
            return None
        if df is None or df.empty:
            return None
        if name in POOLED:
            df = df[df["table_name"] == name]
            if df.empty:
                return None
            strs, nums = SCHEMAS[name]
            df = df[["event_id", "time"] + strs + nums].copy()
        else:
            df = df.copy()
        df["time"] = _utc_naive(df["time"])
        return df.sort_values("time").reset_index(drop=True)
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["time"], dtype=TEXT_COLUMNS).sort_values("time").reset_index(drop=True)