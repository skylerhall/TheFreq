"""
Generation engine v3 — renders stems, not sums.

Loops and songs are built as separate kick/snare/hat/perc/bass/synth/fx
stems and mixed through app.mixing (EQ carving, kick-sidechain on bass
and synth, reverb sends, saturation, limiter). Songs additionally get:

  chord movement — bass and synth follow a progression in the
                   reference's key (minor: i-VI-III-VII, major:
                   I-V-vi-IV), pitched per bar
  fills          — snare builds in the last bar of every section
  risers         — synthesized noise sweeps into high-energy sections
  kick drops     — the beat cuts out for the final half-bar before a
                   big section, so the downbeat lands harder
  mastering      — if Matchering is installed and a reference is
                   active, the final mix is matched to the reference's
                   loudness and EQ character (song_*_mastered.wav)

Everything is seeded and logged to dataset.jsonl.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf

from .analysis import Fingerprint
from .matcher import timbre_similarity
from . import mixing
from . import preferences

SR = 44100
OUT_DIR = Path.home() / ".samplematch" / "generated"
DATASET = Path.home() / ".samplematch" / "dataset.jsonl"

STEPS_PER_BAR = 16
DRUM_ROLES = ("kick", "snare", "hat", "perc")

PROGRESSIONS = {
    "minor": [0, 8, 3, 10],   # i  VI  III  VII
    "major": [0, 7, 9, 5],    # I  V   vi   IV
}


# ---------------------------------------------------------------- picking

def _tone_score(s: dict, tone_bias: float) -> float:
    if tone_bias == 0.0:
        return 0.0
    c = min(s["fp"].spectral_centroid / 8000.0, 1.0)
    return tone_bias * (c - 0.5)


def _weighted_pick(pool: list[dict], scores: list[float], rng: random.Random) -> dict:
    lo = min(scores)
    w = [(s - lo + 0.05) ** 3 * preferences.sample_prior(item["path"])
         for s, item in zip(scores, pool)]
    r = rng.uniform(0, sum(w))
    acc = 0.0
    for item, wi in zip(pool, w):
        acc += wi
        if r <= acc:
            return item
    return pool[-1]


def pick_kit(samples: list[dict], ref: Fingerprint | None, rng: random.Random,
             tone_bias: float = 0.0, exclude: set | None = None) -> dict:
    """Each role gets a LIST of 1-2 samples for round-robin alternation."""
    kit = {}
    exclude = exclude or set()
    for role in DRUM_ROLES:
        pool = [s for s in samples
                if s.get("category") == role and s.get("role") == "oneshot"
                and s["path"] not in exclude]
        if not pool:
            continue
        def score(s):
            t = timbre_similarity(ref, s["fp"]) if ref is not None else 0.5
            return t + 0.6 * _tone_score(s, tone_bias)
        scores = [score(s) for s in pool]
        first = _weighted_pick(pool, scores, rng)
        picks = [first]
        rest = [(s, sc) for s, sc in zip(pool, scores) if s["path"] != first["path"]]
        if rest and role in ("hat", "perc", "snare"):   # alternate the top layers
            picks.append(_weighted_pick([r[0] for r in rest], [r[1] for r in rest], rng))
        kit[role] = picks
    return kit


def pick_loop(samples: list[dict], ref: Fingerprint | None, rng: random.Random,
              tone_bias: float = 0.0) -> dict | None:
    """A musical loop from the library to layer as a bed (the human element)."""
    pool = [s for s in samples if s.get("role") == "loop"
            and 1.0 < s["fp"].duration < 20.0 and s["fp"].tempo > 0]
    if not pool:
        return None
    def score(s):
        t = timbre_similarity(ref, s["fp"]) if ref is not None else 0.5
        k = 1.0 if (ref is not None and s["fp"].key_index == ref.key_index) else 0.0
        return t + 0.4 * k + 0.6 * _tone_score(s, tone_bias)
    return _weighted_pick(pool, [score(s) for s in pool], rng)


def pick_tonal(samples: list[dict], category: str, ref: Fingerprint | None,
               rng: random.Random, tone_bias: float = 0.0) -> dict | None:
    pool = [s for s in samples if s.get("category") == category]
    if not pool:
        return None
    def score(s):
        t = timbre_similarity(ref, s["fp"]) if ref is not None else 0.5
        k = 1.0 if (ref is not None and s["fp"].key_index == ref.key_index) else 0.0
        return t + 0.5 * k + 0.6 * _tone_score(s, tone_bias)
    return _weighted_pick(pool, [score(s) for s in pool], rng)


def ref_density(ref: Fingerprint | None, fallback: float = 0.5) -> float:
    if ref is None:
        return fallback
    d = 0.22 + min(ref.onset_rate / 9.0, 1.0) * 0.45 + ref.percussive_ratio * 0.15
    return round(min(max(d, 0.2), 0.85), 2)


# ---------------------------------------------------------------- patterns

def gen_drum_pattern(bars: int, density: float, rng: random.Random) -> dict[str, list[dict]]:
    total = bars * STEPS_PER_BAR
    pat: dict[str, list[dict]] = {r: [] for r in DRUM_ROLES}
    for bar in range(bars):
        off = bar * STEPS_PER_BAR
        pat["kick"].append({"step": off, "vel": 1.0})
        for cand in (3, 6, 7, 8, 10, 11, 14):
            if rng.random() < 0.12 + 0.30 * density:
                pat["kick"].append({"step": off + cand, "vel": rng.uniform(0.7, 0.95)})
        for s in (4, 12):
            pat["snare"].append({"step": off + s, "vel": 1.0})
        for cand in (7, 9, 11, 13, 15):
            if rng.random() < 0.08 + 0.22 * density:
                pat["snare"].append({"step": off + cand, "vel": rng.uniform(0.25, 0.45)})
        step_every = 4 if density < 0.3 else (2 if density < 0.7 else 1)
        for s in range(0, STEPS_PER_BAR, step_every):
            if rng.random() < 0.92:
                pat["hat"].append({"step": off + s,
                                   "vel": 1.0 if s % 4 == 0 else rng.uniform(0.5, 0.75)})
        for cand in (2, 5, 9, 10, 13, 14):
            if rng.random() < 0.10 + 0.15 * density:
                pat["perc"].append({"step": off + cand, "vel": rng.uniform(0.5, 0.8)})
    for role in pat:
        seen, out = set(), []
        for h in sorted(pat[role], key=lambda h: h["step"]):
            if h["step"] not in seen and h["step"] < total:
                seen.add(h["step"]); out.append(h)
        pat[role] = out
    return pat


def add_fill(pattern: dict, bars: int, rng: random.Random) -> dict:
    """Snare build over the last half-bar; kick drops out under it."""
    pat = {r: list(h) for r, h in pattern.items()}
    last = (bars - 1) * STEPS_PER_BAR
    cut = last + 8
    pat["kick"] = [h for h in pat.get("kick", []) if h["step"] < cut]
    pat["snare"] = [h for h in pat.get("snare", []) if h["step"] < cut]
    for i, s in enumerate(range(cut, last + STEPS_PER_BAR)):
        pat.setdefault("snare", []).append(
            {"step": s, "vel": 0.4 + 0.075 * i + rng.uniform(-0.05, 0.05)})
    return pat


# ---------------------------------------------------------------- rendering

def _load_oneshot(path: str, max_seconds: float = 2.5) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True, duration=max_seconds)
    n = min(len(y), int(0.01 * SR))
    if n > 0:
        y[-n:] *= np.linspace(1, 0, n)
    return y


def render_stems(pattern: dict, kit: dict, bpm: float, bars: int,
                 swing: float = 0.0, length: int | None = None,
                 offset: int = 0,
                 stems: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Place hits into per-role stem buffers (creates or extends `stems`)."""
    step_sec = 60.0 / bpm / 4.0
    block_len = int(bars * STEPS_PER_BAR * step_sec * SR)
    total = length if length is not None else block_len + SR
    if stems is None:
        stems = {}
    rng = random.Random((offset, bars, bpm).__hash__())
    bufs = {}
    for r in pattern:
        if r in kit:
            picks = kit[r] if isinstance(kit[r], list) else [kit[r]]
            bufs[r] = [_load_oneshot(p["path"]) for p in picks]
    for role, hits in pattern.items():
        variants = bufs.get(role)
        if not variants:
            continue
        stem = stems.setdefault(role, np.zeros(total))
        for n, h in enumerate(hits):
            buf = variants[n % len(variants)]
            t = h["step"] * step_sec
            if swing > 0 and h["step"] % 2 == 1:
                t += swing * step_sec * 0.5
            # humanization: micro-timing (up to ~4ms) and velocity breath
            if h["step"] % STEPS_PER_BAR != 0:      # keep downbeats locked
                t += rng.uniform(-0.004, 0.004)
            vel = h["vel"] * rng.uniform(0.92, 1.05)
            i = offset + int(t * SR)
            j = min(i + len(buf), len(stem))
            if 0 <= i < len(stem):
                stem[i:j] += buf[: j - i] * vel
    return stems


def mutate_pattern(pattern: dict, rng: random.Random, amount: float = 0.15) -> dict:
    """Per-block variation so repeats never play back identically."""
    pat = {}
    for role, hits in pattern.items():
        out = []
        for h in hits:
            if role != "kick" and h["step"] % STEPS_PER_BAR not in (0, 4, 12) \
               and rng.random() < amount:
                continue  # drop a non-essential hit
            out.append(dict(h))
        # occasionally add a ghost hit
        if role in ("perc", "hat", "snare") and rng.random() < amount * 2:
            bar = rng.randrange(max(1, len(hits) // 4 or 1))
            out.append({"step": bar * STEPS_PER_BAR + rng.choice((3, 7, 11, 14)),
                        "vel": rng.uniform(0.25, 0.5)})
        pat[role] = out
    return pat


def make_riser(seconds: float) -> np.ndarray:
    """Noise sweep: rising highpass cutoff + volume ramp."""
    n = int(seconds * SR)
    rng = np.random.default_rng(3)
    noise = rng.standard_normal(n)
    ramp = np.linspace(0.0, 1.0, n) ** 2
    # crude rising-brightness: crossfade lowpassed -> raw noise
    lo = mixing.lowpass(noise, 800)
    return (lo * (1 - ramp) + noise * ramp) * ramp * 0.5


def _pitch_align(y: np.ndarray, sample_key: int, ref_key: int) -> np.ndarray:
    shift = ((ref_key - sample_key + 6) % 12) - 6
    if shift == 0:
        return y
    return librosa.effects.pitch_shift(y, sr=SR, n_steps=float(shift))


# ---------------------------------------------------------------- loop

def render_loop(samples: list[dict], ref: Fingerprint | None, *, bpm: float | None,
                bars: int = 2, density: float | None = 0.5, swing: float = 0.0,
                seed: int | None = None, tone_bias: float = 0.0,
                tempo_scale: float = 1.0) -> dict:
    seed = seed if seed is not None else random.randrange(1_000_000)
    rng = random.Random(seed)
    bpm = (bpm or (ref.tempo if ref else 120.0)) * tempo_scale
    if density is None:
        density = preferences.preferred_density(ref_density(ref))
    swing = preferences.preferred_swing(swing) if swing == 0.0 else swing

    kit = pick_kit(samples, ref, rng, tone_bias)
    if "kick" not in kit or "snare" not in kit:
        raise ValueError("Library needs at least kick and snare one-shots (index it first)")

    pattern = gen_drum_pattern(bars, density, rng)
    stems = render_stems(pattern, kit, bpm, bars, swing)
    audio = mixing.mix_stems(stems)
    loop_len = int(bars * STEPS_PER_BAR * (60.0 / bpm / 4.0) * SR)
    audio = audio[:loop_len]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"loop_{int(bpm)}bpm_{bars}bar_s{seed}.wav"
    sf.write(out, audio, SR)

    record = {
        "type": "loop", "file": str(out), "seed": seed, "bpm": bpm, "bars": bars,
        "density": density, "swing": swing, "tone_bias": tone_bias,
        "kit": {r: [p["path"] for p in kit[r]] for r in kit},
        "pattern": pattern, "mixed": True, "created": time.time(),
    }
    with open(DATASET, "a") as f:
        f.write(json.dumps(record) + "\n")
    return record


# ---------------------------------------------------------------- song

def render_song(samples: list[dict], ref: Fingerprint | None,
                structure: dict | None, *, bpm: float | None = None,
                target_seconds: float = 180.0, seed: int | None = None,
                tone_bias: float = 0.0, tempo_scale: float = 1.0,
                ref_audio: str | None = None,
                neural_bed: np.ndarray | None = None) -> dict:
    seed = seed if seed is not None else random.randrange(1_000_000)
    rng = random.Random(seed)
    bpm = (bpm or (ref.tempo if ref else 120.0)) * tempo_scale
    bar_sec = 4 * 60.0 / bpm
    bar_len = int(bar_sec * SR)

    # --- arrangement arc from reference structure ---
    if structure and structure.get("sections"):
        total_ref = sum(s["end"] - s["start"] for s in structure["sections"]) or 1.0
        arc = [{"level": float(s.get("level", 0.5)),
                "bars": max(4, int(round((s["end"] - s["start"]) / total_ref
                                         * target_seconds / bar_sec / 4)) * 4)}
               for s in structure["sections"]]
    else:
        arc = [{"level": l, "bars": b} for l, b in
               ((0.2, 8), (0.5, 16), (0.85, 16), (0.3, 8),
                (0.55, 16), (0.9, 24), (0.2, 8))]
    while sum(a["bars"] for a in arc) * bar_sec > target_seconds + 20 and len(arc) > 3:
        arc.pop()

    # --- sounds ---
    kit = pick_kit(samples, ref, rng, tone_bias)
    if "kick" not in kit or "snare" not in kit:
        raise ValueError("Library needs at least kick and snare one-shots")
    used = {p["path"] for r in kit for p in kit[r]}
    alt = pick_kit(samples, ref, rng, tone_bias, exclude=used)
    alt_kit = dict(kit)
    for r in ("hat", "perc"):
        if r in alt:
            alt_kit[r] = alt[r]

    bass = pick_tonal(samples, "bass", ref, rng, tone_bias)
    synth = pick_tonal(samples, "synth", ref, rng, tone_bias)
    loop_s = pick_loop(samples, ref, rng, tone_bias)

    # loop bed: time-stretch to song bpm, key-align, fit to one bar-multiple
    loop_bed = None
    if loop_s is not None:
        try:
            ly, _ = librosa.load(loop_s["path"], sr=SR, mono=True, duration=16.0)
            src_bpm = loop_s["fp"].tempo
            # choose the tempo interpretation closest to song bpm (half/double time)
            cands = [src_bpm * r for r in (0.5, 1.0, 2.0)]
            eff = min(cands, key=lambda c: abs(c - bpm))
            rate = bpm / eff
            if 0.5 <= rate <= 2.0 and abs(rate - 1.0) > 0.01:
                ly = librosa.effects.time_stretch(ly, rate=rate)
            if ref is not None and loop_s["fp"].percussive_ratio < 0.6:
                ly = _pitch_align(ly, loop_s["fp"].key_index, ref.key_index)
            n_bars_fit = max(1, int(round(len(ly) / bar_len)))
            target = min(n_bars_fit, 4) * bar_len
            if len(ly) < target:
                ly = np.tile(ly, int(np.ceil(target / max(len(ly), 1))))
            loop_bed = ly[:target]
            fade = int(0.01 * SR)
            loop_bed[-fade:] *= np.linspace(1, 0, fade)
        except Exception:
            loop_bed = None

    # tonal buffers: one bar long, key-aligned, then pitched per chord degree
    degrees = PROGRESSIONS.get(ref.key_mode if ref else "minor", PROGRESSIONS["minor"])
    tonal: dict[str, dict[int, np.ndarray]] = {}
    for name, s in (("bass", bass), ("synth", synth)):
        if not s:
            continue
        y, _ = librosa.load(s["path"], sr=SR, mono=True, duration=bar_sec)
        if ref is not None:
            y = _pitch_align(y, s["fp"].key_index, ref.key_index)
        if len(y) < bar_len:
            y = np.tile(y, int(np.ceil(bar_len / max(len(y), 1))))
        y = y[:bar_len]
        fade = int(0.01 * SR)
        y[-fade:] *= np.linspace(1, 0, fade)
        tonal[name] = {0: y}
        for deg in set(degrees) - {0}:
            n = deg if deg <= 6 else deg - 12   # nearest direction
            tonal[name][deg] = librosa.effects.pitch_shift(y, sr=SR, n_steps=float(n))

    if neural_bed is not None and len(neural_bed) > bar_len:
        nb = neural_bed
        n_bars_fit = max(1, min(8, int(round(len(nb) / bar_len))))
        target = n_bars_fit * bar_len
        if len(nb) < target:
            nb = np.tile(nb, int(np.ceil(target / len(nb))))
        neural_bed = nb[:target].copy()
        fade = int(0.02 * SR)
        neural_bed[:fade] *= np.linspace(0, 1, fade)
        neural_bed[-fade:] *= np.linspace(1, 0, fade)

    base_density = preferences.preferred_density(ref_density(ref))

    pat_cache: dict[int, dict] = {}
    def pattern_for(level: float) -> dict:
        bucket = min(3, int(level * 4))
        if bucket not in pat_cache:
            d = min(0.9, max(0.15, base_density * (0.55 + 0.9 * level)))
            pat_cache[bucket] = gen_drum_pattern(4, d, random.Random((seed, bucket).__hash__()))
        return pat_cache[bucket]

    total_bars = sum(a["bars"] for a in arc)
    total_len = total_bars * bar_len + SR
    stems: dict[str, np.ndarray] = {}
    cursor_bar = 0
    section_log = []

    for idx, sec in enumerate(arc):
        level, bars = sec["level"], sec["bars"]
        next_level = arc[idx + 1]["level"] if idx + 1 < len(arc) else None
        sec_kit = alt_kit if level > 0.7 else kit
        pattern = pattern_for(level)
        is_edge = idx == 0 or idx == len(arc) - 1
        n_blocks = max(1, bars // 4)

        for blk in range(n_blocks):
            last_block = blk == n_blocks - 1
            pat = {r: h for r, h in pattern.items()}
            if level < 0.3:
                pat.pop("perc", None)
            if level < 0.15:
                pat.pop("hat", None)
            # never repeat a block verbatim
            if blk > 0:
                pat = mutate_pattern(pat, rng, amount=0.12 + 0.08 * level)
            # transition logic in the final block of the section
            if last_block and next_level is not None:
                pat = add_fill(pat, 4, rng)
            offset = (cursor_bar + blk * 4) * bar_len
            render_stems(pat, sec_kit, bpm, 4, length=total_len,
                         offset=offset, stems=stems)

            # neural bed: the harmonic/melodic canvas under everything
            if neural_bed is not None and level > 0.2:
                stem = stems.setdefault("neural", np.zeros(total_len))
                g = 0.35 + 0.3 * level
                i = offset
                while i < offset + 4 * bar_len:
                    j = min(i + len(neural_bed), offset + 4 * bar_len, total_len)
                    stem[i:j] += neural_bed[: j - i] * g
                    i += len(neural_bed)

            # loop bed carries mid/high sections (the human-played element)
            if loop_bed is not None and level > 0.3:
                stem = stems.setdefault("loop", np.zeros(total_len))
                g = 0.25 + 0.3 * level
                i = offset
                while i < offset + 4 * bar_len:
                    j = min(i + len(loop_bed), offset + 4 * bar_len, total_len)
                    stem[i:j] += loop_bed[: j - i] * g
                    i += len(loop_bed)

            # tonal layers, chord per bar
            for name, gain0, gain1, min_level in (("bass", 0.30, 0.35, 0.0),
                                                  ("synth", 0.15, 0.40, 0.35)):
                if name not in tonal or level <= min_level:
                    continue
                if name == "bass" and is_edge and level < 0.35:
                    continue
                stem = stems.setdefault(name, np.zeros(total_len))
                g = gain0 + gain1 * level
                for bar in range(4):
                    deg = degrees[(cursor_bar + blk * 4 + bar) % len(degrees)]
                    buf = tonal[name].get(deg, tonal[name][0])
                    i = offset + bar * bar_len
                    j = min(i + bar_len, total_len)
                    stem[i:j] += buf[: j - i] * g

        # transition FX into the next section
        if next_level is not None:
            end = (cursor_bar + bars) * bar_len
            fx = stems.setdefault("fx", np.zeros(total_len))
            # reversed-cymbal style sweep: reversed hat buffer into the downbeat
            hat_pick = (sec_kit.get("hat") or sec_kit.get("snare"))
            if hat_pick:
                hp = hat_pick[0] if isinstance(hat_pick, list) else hat_pick
                rb = _load_oneshot(hp["path"], max_seconds=1.5)[::-1].copy()
                if len(rb) > SR // 10:
                    rb = np.interp(np.linspace(0, len(rb) - 1, int(bar_sec * SR * 0.9)),
                                   np.arange(len(rb)), rb)  # stretch to ~1 bar
                    rb *= np.linspace(0.1, 1.0, len(rb)) ** 1.5
                    i = max(0, end - len(rb))
                    fx[i:end] += rb[: end - i] * 0.7
            if next_level > 0.65 and next_level > level:
                # riser + kick/bass drop before a big section
                riser = make_riser(min(2 * bar_sec, 4.0))
                i = max(0, end - len(riser))
                fx[i:end] += riser[: end - i]
                for r in ("kick", "bass", "loop"):
                    if r in stems:
                        half = bar_len // 2
                        stems[r][end - half: end] *= np.linspace(1, 0, half)
                # impact on the landing downbeat: sub thump + kick, wet
                if end < total_len:
                    t = np.linspace(0, 0.6, int(0.6 * SR))
                    sub = np.sin(2 * np.pi * 50 * t) * np.exp(-t * 6)
                    j = min(end + len(sub), total_len)
                    fx[end:j] += sub[: j - end] * 0.9

        cursor_bar += bars
        section_log.append({"level": round(level, 2), "bars": bars,
                            "kit": "alt" if level > 0.7 else "main"})

    audio = mixing.mix_stems(stems)[: cursor_bar * bar_len]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"song_{int(bpm)}bpm_s{seed}.wav"
    sf.write(out, audio, SR)

    mastered = None
    if ref_audio and Path(ref_audio).is_file():
        m_out = OUT_DIR / f"song_{int(bpm)}bpm_s{seed}_mastered.wav"
        if mixing.master_against_reference(out, ref_audio, m_out):
            mastered = str(m_out)

    record = {
        "type": "song", "file": str(out), "mastered_file": mastered,
        "seed": seed, "bpm": bpm,
        "duration_sec": round(cursor_bar * bar_sec, 1),
        "base_density": base_density,
        "progression": degrees,
        "arrangement": section_log,
        "kit": {r: [p["path"] for p in kit[r]] for r in kit},
        "alt_kit": {r: [p["path"] for p in alt_kit[r]] for r in alt_kit},
        "tone_bias": tone_bias,
        "bass": bass["path"] if bass else None,
        "synth": synth["path"] if synth else None,
        "loop_sample": loop_s["path"] if loop_s else None,
        "neural_bed": neural_bed is not None,
        "pitched_to_ref_key": bool(ref and tonal),
        "from_reference_structure": bool(structure),
        "created": time.time(),
    }
    with open(DATASET, "a") as f:
        f.write(json.dumps(record) + "\n")
    return record
