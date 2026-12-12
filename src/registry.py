"""Local model registry (a folder). Layout:

  models/champions.json                 which model currently serves each metric
  models/<version>/<name>.joblib        saved model bundles of one training run

Later this can be mirrored to the Hopsworks Model Registry once Hopsworks is reachable.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib

MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))


def new_version():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


def save_bundle(version, name, bundle):
    d = MODELS_DIR / version
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, d / f"{name}.joblib", compress=3)


def load_bundle(version, name):
    return joblib.load(MODELS_DIR / version / f"{name}.joblib")


def load_champions():
    p = MODELS_DIR / "champions.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_champions(champions):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "champions.json").write_text(json.dumps(champions, indent=2, default=float))