"""
Learned sample classifier (step 1 of the neural roadmap).

Bootstrap strategy — no manual labeling required:

  1. TRUSTED LABELS: files whose category came from filename/folder
     keywords ("808_kick.wav", "Snares/rim_03.wav") are high-precision.
     They become the training set.
  2. TRAIN: a gradient-boosted classifier on the audio fingerprint
     features (MFCCs, spectral shape, percussiveness, duration). Held-out
     validation accuracy is reported per class, so you know exactly what
     the model is good at before trusting it.
  3. APPLY: every sample that was labeled by the *feature heuristics*
     (i.e. its filename said nothing) gets re-labeled by the model —
     usually the messy "Misc/one-shots" corners of a library.

The model keeps improving as your library grows: retrain any time.
Model file: ~/.samplematch/models/classifier.joblib

Scaling seam: to go neural later (train on NSynth spectrograms with
TF/PyTorch), only `train()` and `predict_category()` change — the DB
hooks, API, and UI stay identical.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .paths import DATA_ROOT

import numpy as np

from .analysis import Fingerprint
from .classifier import _keyword_category
from . import indexer

MODEL_PATH = DATA_ROOT / "models" / "classifier.joblib"
META_PATH = MODEL_PATH.with_suffix(".json")

# categories the model learns (song/loop stay duration-based)
CLASSES = ["kick", "snare", "hat", "perc", "bass", "synth", "fx", "vocal"]
MIN_PER_CLASS = 12

_loaded = {"model": None, "mtime": None}


def features(fp: Fingerprint) -> np.ndarray:
    return np.concatenate([
        [min(fp.duration, 30.0) / 30.0,
         fp.spectral_centroid / 8000.0,
         fp.spectral_bandwidth / 8000.0,
         fp.spectral_rolloff / 12000.0,
         fp.spectral_flatness,
         fp.zero_crossing_rate,
         fp.rms,
         min(fp.onset_rate / 12.0, 1.0),
         fp.percussive_ratio],
        np.array(fp.mfcc_mean) / 100.0,
        np.array(fp.mfcc_std) / 100.0,
    ])


def _training_rows() -> tuple[np.ndarray, np.ndarray, dict]:
    """Samples with keyword-derived labels = trusted training data."""
    X, y = [], []
    counts: dict[str, int] = {}
    for s in indexer.load_all_samples():
        cat = _keyword_category(s["path"])
        if cat not in CLASSES:
            continue
        X.append(features(s["fp"]))
        y.append(cat)
        counts[cat] = counts.get(cat, 0) + 1
    return np.array(X), np.array(y), counts


def train() -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    import joblib

    X, y, counts = _training_rows()
    usable = [c for c in CLASSES if counts.get(c, 0) >= MIN_PER_CLASS]
    if len(usable) < 2:
        return {"trained": False,
                "error": f"Not enough keyword-labeled samples yet. Need "
                         f">={MIN_PER_CLASS} per class in >=2 classes; have {counts}. "
                         f"Index more (well-named) packs or fetch from Freesound."}
    mask = np.isin(y, usable)
    X, y = X[mask], y[mask]

    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=7,
                                          stratify=y)
    model = HistGradientBoostingClassifier(max_iter=300, random_state=7)
    model.fit(Xtr, ytr)

    pred = model.predict(Xva)
    acc = float(accuracy_score(yva, pred))
    report = classification_report(yva, pred, output_dict=True, zero_division=0)
    per_class = {c: round(report[c]["f1-score"], 3) for c in usable if c in report}

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    meta = {"trained_at": time.time(), "n_train": int(len(Xtr)),
            "n_val": int(len(Xva)), "accuracy": round(acc, 3),
            "classes": usable, "per_class_f1": per_class,
            "class_counts": counts}
    META_PATH.write_text(json.dumps(meta))
    _loaded["model"] = model
    _loaded["mtime"] = MODEL_PATH.stat().st_mtime
    return {"trained": True, **meta}


def get_model():
    """Lazy-load the trained model (reloads if the file changed)."""
    if not MODEL_PATH.is_file():
        return None
    mtime = MODEL_PATH.stat().st_mtime
    if _loaded["model"] is None or _loaded["mtime"] != mtime:
        import joblib
        _loaded["model"] = joblib.load(MODEL_PATH)
        _loaded["mtime"] = mtime
    return _loaded["model"]


def predict_category(fp: Fingerprint) -> str | None:
    model = get_model()
    if model is None:
        return None
    return str(model.predict(features(fp).reshape(1, -1))[0])


def status() -> dict:
    if not META_PATH.is_file():
        return {"trained": False}
    try:
        return {"trained": True, **json.loads(META_PATH.read_text())}
    except Exception:
        return {"trained": False}


def apply_to_library() -> dict:
    """Re-label every sample whose category came from heuristics (no
    keyword hit) using the trained model. Keyword labels are left alone —
    they're the ground truth the model was trained on."""
    model = get_model()
    if model is None:
        return {"applied": False, "error": "No trained model — train first."}

    conn = indexer.get_db()
    changed = 0
    scanned = 0
    try:
        rows = conn.execute(
            "SELECT id, path, fingerprint, category, role FROM samples "
            "WHERE error IS NULL").fetchall()
        for r in rows:
            if r["role"] == "song":
                continue
            if _keyword_category(r["path"]) is not None:
                continue  # trusted label, don't touch
            scanned += 1
            try:
                fp = Fingerprint.from_json(r["fingerprint"])
            except Exception:
                continue
            new_cat = predict_category(fp)
            if new_cat and new_cat != r["category"]:
                # respect duration: long files stay loops regardless
                if r["role"] == "loop" and new_cat in ("kick", "snare", "hat", "perc"):
                    new_cat = "loop"
                if new_cat != r["category"]:
                    conn.execute("UPDATE samples SET category = ? WHERE id = ?",
                                 (new_cat, r["id"]))
                    changed += 1
        conn.commit()
    finally:
        conn.close()
    return {"applied": True, "scanned": scanned, "relabeled": changed}
