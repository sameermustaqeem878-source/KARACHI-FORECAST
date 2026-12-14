"""Model registry.

Local layout (always used as a cache):
  models/champions.json                 which model currently serves each metric
  models/<version>/<name>.joblib        saved model bundles of one training run

With STORE_BACKEND=hopsworks the same functions also use Hopsworks:
  * every CHAMPION bundle is uploaded to the Hopsworks Model Registry (model name kf_<name>_<version>)
  * the champion table is stored in the `champions` table of the Feature Store (latest row wins)
  * a bundle missing locally (fresh GitHub Actions runner) is downloaded from the Model Registry
"""
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib

from src import store

MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))


def _hops():
    return store.BACKEND == "hopsworks"


def _model_name(version, name):
    return f"kf_{name}_{version}".lower()


def new_version():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


def save_bundle(version, name, bundle):
    d = MODELS_DIR / version
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, d / f"{name}.joblib", compress=3)


def _get_model(mr, mname):
    """Hopsworks returns None (or raises, depending on the version) when the model does not exist."""
    try:
        return mr.get_model(mname, version=1)
    except Exception:
        return None


def _upload(version, name, info):
    mr = store.project().get_model_registry()
    mname = _model_name(version, name)
    if _get_model(mr, mname) is not None:
        return                                   # already uploaded
    metrics = {k: float(info[k]) for k in ("rmse", "mae", "r2", "brier", "roc_auc") if isinstance(info.get(k), (int, float))}
    model = mr.python.create_model(name=mname, metrics=metrics or None,
                                   description=f"{name} ({info.get('family')}) trained {info.get('trained_at', '')}")
    path = str(MODELS_DIR / version / f"{name}.joblib")
    try:                                         # by default Hopsworks MOVES the file; we want a copy
        model.save(path, keep_original_files=True)
    except TypeError:                            # older client without that option
        model.save(path)
    print(f"model registry: uploaded {mname}")


def load_bundle(version, name):
    path = MODELS_DIR / version / f"{name}.joblib"
    if not path.exists() and _hops():
        mr = store.project().get_model_registry()
        mname = _model_name(version, name)
        model = _get_model(mr, mname)
        if model is None:
            raise FileNotFoundError(f"model {mname} is not in the Hopsworks Model Registry")
        src = Path(model.download())
        f = src if src.is_file() else next(src.rglob("*.joblib"))
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, path)
    return joblib.load(path)


def load_champions():
    if _hops():
        rows = store.read_rows("champions")
        if rows is not None and not rows.empty:
            return json.loads(rows.iloc[-1]["payload"])
    p = MODELS_DIR / "champions.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_champions(champions):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "champions.json").write_text(json.dumps(champions, indent=2, default=float))
    if _hops():
        for info in champions.values():
            if (MODELS_DIR / info["version"] / f"{info['file']}.joblib").exists():
                _upload(info["version"], info["file"], info)
        store.append_rows("champions", [{"time": datetime.now(timezone.utc),
                                         "payload": json.dumps(champions, default=float)}])