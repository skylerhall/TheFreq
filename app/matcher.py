"""
Matching engine.

Scores every indexed sample against the reference song's fingerprint.
The score blends three musically meaningful components:

  timbre     — cosine similarity of the feature vector (MFCCs + spectral shape)
  key        — circle-of-fifths compatibility between sample key and reference key
  tempo      — how cleanly the sample's tempo fits the reference (1x, 0.5x, 2x count)

Weights are adjustable per-request so the UI can expose sliders later.
"""

from __future__ import annotations

import numpy as np

from .analysis import Fingerprint

# Circle of fifths distance between pitch classes (0 = same key)
def _fifths_distance(a: int, b: int) -> int:
    # position on circle of fifths = (pc * 7) mod 12
    pa, pb = (a * 7) % 12, (b * 7) % 12
    d = abs(pa - pb)
    return min(d, 12 - d)


def key_compatibility(ref: Fingerprint, s: Fingerprint) -> float:
    """1.0 = same key; relative major/minor and neighbors on the circle score high."""
    d = _fifths_distance(ref.key_index, s.key_index)
    same_mode = ref.key_mode == s.key_mode
    # relative major/minor (e.g. C major <-> A minor)
    relative = (
        not same_mode
        and ((ref.key_mode == "major" and (ref.key_index - s.key_index) % 12 == 3)
             or (ref.key_mode == "minor" and (s.key_index - ref.key_index) % 12 == 3))
    )
    if d == 0 and same_mode:
        return 1.0
    if relative:
        return 0.95
    base = max(0.0, 1.0 - d / 6.0)
    return base * (1.0 if same_mode else 0.8)


def tempo_compatibility(ref_tempo: float, s_tempo: float) -> float:
    """Best fit across musically useful ratios (half/double time etc.)."""
    if ref_tempo <= 0 or s_tempo <= 0:
        return 0.5
    best = 0.0
    for ratio in (0.5, 2 / 3, 0.75, 1.0, 1.5, 2.0):
        target = ref_tempo * ratio
        diff = abs(s_tempo - target) / target
        best = max(best, max(0.0, 1.0 - diff * 4.0))  # 25% off => 0
    return best


def timbre_similarity(ref: Fingerprint, s: Fingerprint) -> float:
    a, b = ref.feature_vector(), s.feature_vector()
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
    cos = float(np.dot(a, b) / denom)
    return (cos + 1.0) / 2.0  # map [-1,1] -> [0,1]


def score_sample(ref: Fingerprint, s: Fingerprint,
                 w_timbre: float = 0.5, w_key: float = 0.25, w_tempo: float = 0.25) -> dict:
    t = timbre_similarity(ref, s)
    k = key_compatibility(ref, s)
    tp = tempo_compatibility(ref.tempo, s.tempo)
    total = w_timbre * t + w_key * k + w_tempo * tp
    return {"score": total, "timbre": t, "key": k, "tempo": tp}


def rank_library(ref: Fingerprint, samples: list[dict],
                 weights: dict | None = None, limit: int = 50) -> list[dict]:
    w = {"w_timbre": 0.5, "w_key": 0.25, "w_tempo": 0.25}
    if weights:
        w.update({k: float(v) for k, v in weights.items() if k in w})
    # normalize weights
    total_w = sum(w.values()) or 1.0
    w = {k: v / total_w for k, v in w.items()}

    results = []
    for s in samples:
        comp = score_sample(ref, s["fp"], **w)
        results.append({
            "id": s["id"],
            "filename": s["filename"],
            "path": s["path"],
            "folder": s["folder"],
            "tempo": round(s["fp"].tempo, 1),
            "key": s["fp"].key,
            "duration": round(s["fp"].duration, 2),
            "percussive_ratio": round(s["fp"].percussive_ratio, 3),
            "brightness": round(s["fp"].spectral_centroid, 0),
            "score": round(comp["score"], 4),
            "components": {k: round(v, 3) for k, v in comp.items() if k != "score"},
        })
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:limit]
