"""
Preference learning — the model that updates in real time.

Every 👍/👎 on a generated idea is logged. Aggregated preferences then
bias future generation:

  sample priors — samples that appeared in liked ideas get picked more;
                  disliked ones less (multiplicative weight in the
                  similarity-weighted pick)
  param priors  — liked densities/swings pull the defaults toward what
                  you actually like

No retraining step: the ledger is re-aggregated on each read, so the
very next generation after a thumbs-up already reflects it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .paths import DATA_ROOT

PREFS = DATA_ROOT / "preferences.jsonl"

_cache = {"mtime": None, "sample_scores": {}, "density": None, "swing": None}


def record(idea: dict, liked: bool) -> dict:
    PREFS.parent.mkdir(parents=True, exist_ok=True)
    flat: list[str] = []
    for kit in (idea.get("kit"), idea.get("alt_kit")):
        for v in (kit or {}).values():
            if isinstance(v, list):
                flat.extend(x for x in v if x)
            elif v:
                flat.append(v)
    for v in (idea.get("bass"), idea.get("synth"), idea.get("loop_sample")):
        if v:
            flat.append(v)
    entry = {
        "liked": liked, "time": time.time(),
        "samples": sorted(set(flat)),
        "density": idea.get("density") or idea.get("base_density"),
        "swing": idea.get("swing"),
    }
    with open(PREFS, "a") as f:
        f.write(json.dumps(entry) + "\n")
    _cache["mtime"] = None  # invalidate
    return {"recorded": True, "liked": liked, "samples": len(entry["samples"])}


def _load():
    if not PREFS.is_file():
        _cache.update({"sample_scores": {}, "density": None, "swing": None})
        return
    mtime = PREFS.stat().st_mtime
    if _cache["mtime"] == mtime:
        return
    scores: dict[str, int] = {}
    liked_d, liked_s = [], []
    with open(PREFS) as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            delta = 1 if e.get("liked") else -1
            for s in e.get("samples", []):
                scores[s] = scores.get(s, 0) + delta
            if e.get("liked"):
                if e.get("density") is not None:
                    liked_d.append(float(e["density"]))
                if e.get("swing") is not None:
                    liked_s.append(float(e["swing"]))
    _cache.update({
        "mtime": mtime, "sample_scores": scores,
        "density": sum(liked_d) / len(liked_d) if liked_d else None,
        "swing": sum(liked_s) / len(liked_s) if liked_s else None,
    })


def sample_prior(path: str) -> float:
    """Multiplicative pick-weight: 1.3^score, clamped to [0.2, 4.0]."""
    _load()
    score = _cache["sample_scores"].get(path, 0)
    return float(min(max(1.3 ** score, 0.2), 4.0))


def preferred_density(default: float) -> float:
    _load()
    if _cache["density"] is None:
        return default
    return round(0.7 * default + 0.3 * _cache["density"], 2)


def preferred_swing(default: float) -> float:
    _load()
    if _cache["swing"] is None:
        return default
    return round(0.7 * default + 0.3 * _cache["swing"], 2)


def stats() -> dict:
    _load()
    return {"rated_samples": len(_cache["sample_scores"]),
            "preferred_density": _cache["density"],
            "preferred_swing": _cache["swing"]}
