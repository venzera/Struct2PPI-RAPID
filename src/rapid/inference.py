"""Load the RAPID models and score one chain pair or every edge of a complex."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np

from rapid.features import extract
from rapid.structure import RapidError, parse_chains

MODEL_IDS = {
    "rapid": "RAPID",
    "rapid-lite": "RAPID-Lite",
    "rapid-et": "RAPID-ET",
}
_CACHE: dict[str, object] = {}


def _pin_threads() -> None:
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(key, "1")


def model_dir() -> Path:
    env = os.environ.get("RAPID_MODELS")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "models" / "metadata.json"
        if candidate.is_file():
            return candidate.parent
    raise RapidError("Trained models were not found. Set RAPID_MODELS to the models directory.")


def metadata() -> dict:
    path = model_dir() / "metadata.json"
    return json.loads(path.read_text())


def load_model(model: str):
    _pin_threads()
    model = model.lower()
    if model not in MODEL_IDS:
        raise RapidError(f"Unknown model '{model}'. Expected rapid, rapid-lite, or rapid-et.")
    if model in _CACHE:
        return _CACHE[model]
    meta = metadata()["models"][model]
    path = model_dir() / meta["filename"]
    if meta["format"] == "catboost":
        from catboost import CatBoostRegressor

        booster = CatBoostRegressor()
        booster.load_model(str(path))
        _CACHE[model] = booster
    elif meta["format"] == "joblib":
        _CACHE[model] = joblib.load(path)
    else:
        raise RapidError(f"Unsupported model format {meta['format']}")
    return _CACHE[model]


def feature_vector(record: dict, model: str) -> np.ndarray:
    meta = metadata()["models"][model.lower()]
    columns = meta["columns"]
    zero_fill = set(meta.get("zero_fill", []))
    values = []
    missing = []
    for name in columns:
        if name not in record or record[name] is None:
            missing.append(name)
            values.append(np.nan)
            continue
        try:
            value = float(record[name])
        except (TypeError, ValueError):
            missing.append(name)
            value = np.nan
        if not np.isfinite(value):
            if name in zero_fill:
                value = 0.0
            else:
                missing.append(name)
        values.append(value)
    if any(name not in zero_fill for name in missing):
        absent = [name for name in missing if name not in zero_fill]
        raise RapidError(f"Feature extraction did not produce {', '.join(absent[:8])}.")
    return np.asarray([values], dtype=float)


def predict(pdb_path: str | Path, partner1, partner2, model: str = "rapid", complex_id: str | None = None) -> dict:
    """Score one complex. The returned ΔG is in kcal/mol."""
    _pin_threads()
    model = model.lower()
    path = Path(pdb_path)
    identifier = complex_id or path.stem
    t_all = time.perf_counter()
    try:
        record, times = extract(path, partner1, partner2, model)
        vector = feature_vector(record, model)
        booster = load_model(model)
        t_inf = time.perf_counter()
        prediction = float(np.asarray(booster.predict(vector)).reshape(-1)[0])
        t_infer = time.perf_counter() - t_inf
        warnings = []
        if record.get("unsupported_residues"):
            warnings.append(f"excluded nonstandard residues {record['unsupported_residues']}")
        if record.get("n_missing_backbone"):
            warnings.append(
                f"{record['n_missing_backbone']} residues lack backbone atoms; present atoms were used"
            )
        status = "ok" if not warnings else "ok; " + "; ".join(warnings)
        error = ""
    except RapidError as exc:
        prediction = float("nan")
        times = {"t_features_s": 0.0}
        t_infer = 0.0
        status = "error"
        error = str(exc)
        record = {}
    total = time.perf_counter() - t_all
    p1 = ",".join(parse_chains(partner1))
    p2 = ",".join(parse_chains(partner2))
    return {
        "complex_id": identifier,
        "partner1": p1,
        "partner2": p2,
        "delta_g_kcal_mol": prediction,
        "model": MODEL_IDS[model],
        "model_key": model,
        "feature_seconds": float(times.get("t_features_s", 0.0)),
        "inference_seconds": float(t_infer),
        "total_seconds": float(total),
        "status": status,
        "error": error,
        "n_residues": record.get("n_residues", ""),
        "n_heavy_atoms": record.get("n_heavy_atoms", ""),
        "n_interface_residues": record.get("n_interface_residues", ""),
        "voronoi_executed": record.get("voronoi_executed", ""),
        "stages": {key: float(value) for key, value in times.items() if key != "t_features_s"},
    }


def predict_interfaces(
    pdb_path: str | Path,
    pairs,
    model: str = "rapid",
    complex_id: str | None = None,
) -> list[dict]:
    """Score every chain pair of one assembly.

    Each pair is ``(partner1, partner2)``. A partner is a chain ID or a sequence
    of chain IDs. Chain IDs are passed through as written, so a two-letter ID is
    not split into characters. The model is loaded once and then each pair is
    scored with :func:`predict`.
    """
    model = model.lower()
    load_model(model)
    path = Path(pdb_path)
    stem = complex_id or path.stem
    rows = []
    for partner1, partner2 in pairs:
        p1 = list(partner1) if isinstance(partner1, (list, tuple)) else [partner1]
        p2 = list(partner2) if isinstance(partner2, (list, tuple)) else [partner2]
        p1 = [str(part).strip() for part in p1 if str(part).strip()]
        p2 = [str(part).strip() for part in p2 if str(part).strip()]
        identifier = f"{stem}_{','.join(p1)}_{','.join(p2)}"
        rows.append(predict(path, p1, p2, model=model, complex_id=identifier))
    return rows
