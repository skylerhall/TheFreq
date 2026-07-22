"""
Sample classifier.

Assigns every indexed file a category (kick, snare, hat, perc, bass,
synth, loop, song) and a role (oneshot / loop / song), using two signals:

  1. Filename/folder keywords — sample packs are usually well named,
     so this is high-precision when it hits.
  2. Audio features from the fingerprint — duration, spectral centroid,
     percussive ratio, zero-crossing rate — as the fallback.

Heuristics are deliberately transparent so you can tune them; the seam
for a learned classifier later is just this one function.
"""

from __future__ import annotations

import re
from .analysis import Fingerprint

# keyword -> category (checked against filename AND parent folders)
_KEYWORDS = [
    (r"\bkick|\bbd\b|bassdrum|808(?!.*(bass|sub))", "kick"),
    (r"snare|\bsd\b|rim|clap", "snare"),
    (r"\bhat|hihat|hi-hat|\bhh\b|shaker|ride|cymbal|crash", "hat"),
    (r"perc|conga|bongo|tom\b|tamb|cowbell|clave|snap", "perc"),
    (r"\bbass|\bsub\b|reese|808.*(bass|sub)", "bass"),
    (r"synth|key|pad|lead|pluck|chord|piano|rhodes|arp|motif|melod", "synth"),
    (r"\bloop|groove|break\b|drum.?loop", "loop"),
    (r"vocal|vox|acapella", "vocal"),
    (r"\bfx\b|riser|sweep|impact|downlifter|foley", "fx"),
]


def _keyword_category(path_text: str) -> str | None:
    t = path_text.lower()
    for pattern, cat in _KEYWORDS:
        if re.search(pattern, t):
            return cat
    return None


def _feature_category(fp: Fingerprint) -> str:
    """Fallback when the filename says nothing."""
    d, c = fp.duration, fp.spectral_centroid
    if d > 20.0:
        return "song"
    if d > 1.6:
        return "loop"
    # short one-shots: split percussive vs tonal
    if fp.percussive_ratio > 0.55:
        if c < 900:
            return "kick"
        if c > 4500 or fp.zero_crossing_rate > 0.15:
            return "hat"
        return "snare" if c > 1600 else "perc"
    # tonal one-shot
    return "bass" if c < 700 else "synth"


def _role(fp: Fingerprint, category: str) -> str:
    if category == "song" or fp.duration > 20.0:
        return "song"
    if category == "loop" or fp.duration > 1.6:
        return "loop"
    return "oneshot"


def estimate_bars(fp: Fingerprint) -> float | None:
    """For loops: how many 4/4 bars at the loop's own tempo."""
    if fp.tempo <= 0 or fp.duration <= 0:
        return None
    bar_seconds = 4 * 60.0 / fp.tempo
    bars = fp.duration / bar_seconds
    # snap to sensible musical lengths if close
    for target in (0.5, 1, 2, 4, 8, 16):
        if abs(bars - target) / target < 0.12:
            return float(target)
    return round(bars, 2)


def classify(fp: Fingerprint, path_text: str) -> dict:
    cat = _keyword_category(path_text)
    if cat is None:
        cat = _feature_category(fp)
    # names can say "kick" on a 4-bar loop of kicks — trust duration for role
    role = _role(fp, cat)
    if role != "oneshot" and cat in {"kick", "snare", "hat", "perc"}:
        cat = "loop"
    if role == "song":
        cat = "song"
    return {"category": cat, "role": role, "bars": estimate_bars(fp) if role == "loop" else None}
