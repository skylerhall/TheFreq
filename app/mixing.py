"""
Mixing engine.

Takes the generator's stems (kick/snare/hat/perc/bass/synth/fx) and
produces a mixed, glued master instead of a naive sum:

  per-stem EQ     — highpass carving so layers don't fight (kick owns
                    the lows; hats/synths get their mud cut)
  sidechain       — kick envelope ducks bass and synth: the "breathing"
                    pump that makes generated beats feel produced
  reverb send     — Schroeder reverb on snare/perc/synth for space
  saturation      — gentle tanh warmth on kick/bass and the master bus
  limiter         — smoothed gain-reduction brickwall to competitive
                    loudness without clipping

Also wraps Matchering (optional dependency) for reference mastering:
match the final song's loudness/EQ character to the active reference.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt, lfilter, fftconvolve

SR = 44100


# ---------------------------------------------------------------- primitives

def highpass(y: np.ndarray, freq: float, order: int = 2) -> np.ndarray:
    sos = butter(order, freq, btype="highpass", fs=SR, output="sos")
    return sosfilt(sos, y)


def lowpass(y: np.ndarray, freq: float, order: int = 2) -> np.ndarray:
    sos = butter(order, freq, btype="lowpass", fs=SR, output="sos")
    return sosfilt(sos, y)


def saturate(y: np.ndarray, drive: float = 1.5) -> np.ndarray:
    return np.tanh(y * drive) / np.tanh(drive)


def envelope_follow(y: np.ndarray, attack_ms: float = 5, release_ms: float = 120) -> np.ndarray:
    """Vectorized envelope follower: fast attack via short max-pooling,
    smooth release via a one-pole IIR (lfilter, C speed)."""
    ay = np.abs(y)
    # coarse fast-attack: hold local peaks over ~attack window
    win = max(1, int(SR * attack_ms / 1000.0))
    if win > 1:
        pad = np.concatenate([np.zeros(win - 1), ay])
        strided = np.lib.stride_tricks.sliding_window_view(pad, win)
        ay = strided.max(axis=1)
    a_rel = np.exp(-1.0 / (SR * release_ms / 1000.0))
    return lfilter([1 - a_rel], [1, -a_rel], ay)


def sidechain(target: np.ndarray, trigger: np.ndarray, amount: float = 0.7) -> np.ndarray:
    """Duck `target` by `trigger`'s envelope. amount 0..1 = max reduction."""
    n = min(len(target), len(trigger))
    env = envelope_follow(trigger[:n], attack_ms=3, release_ms=150)
    peak = np.max(env) or 1.0
    gain = 1.0 - amount * (env / peak)
    out = target.copy()
    out[:n] *= gain
    return out


_IR_CACHE: dict = {}

def _reverb_ir(decay: float, seconds: float = 1.2) -> np.ndarray:
    """Synthesized impulse response: exponentially decaying filtered noise."""
    key = (round(decay, 2), seconds)
    if key not in _IR_CACHE:
        n = int(SR * seconds)
        rng = np.random.default_rng(7)
        ir = rng.standard_normal(n) * np.exp(-np.linspace(0, 8.0 / max(decay, 0.05), n))
        ir = lowpass(ir, 6500)           # darken the tail
        ir[0] = 0.0                      # no dry spike
        ir /= (np.max(np.abs(ir)) or 1.0) * 6.0
        _IR_CACHE[key] = ir
    return _IR_CACHE[key]


def schroeder_reverb(y: np.ndarray, decay: float = 0.35, wet: float = 0.25) -> np.ndarray:
    """Convolution reverb (FFT — fast at any length). Name kept for API compat."""
    ir = _reverb_ir(decay)
    rev = fftconvolve(y, ir)[: len(y) + SR]
    dry = np.concatenate([y, np.zeros(SR)])
    rev_padded = np.zeros_like(dry)
    rev_padded[: len(rev)] = rev[: len(dry)]
    return dry + wet * rev_padded


def limiter(y: np.ndarray, ceiling: float = 0.95, release_ms: float = 80) -> np.ndarray:
    """Smoothed gain-reduction limiter."""
    inv = ceiling / np.maximum(np.abs(y), ceiling)   # required gain <= 1
    a_rel = np.exp(-1.0 / (SR * release_ms / 1000.0))
    # smooth the reduction (release), never rise above instantaneous need
    smoothed = lfilter([1 - a_rel], [1, -a_rel], 1.0 - inv)
    gr = 1.0 - np.maximum(smoothed, 1.0 - inv)
    out = y * gr
    return np.clip(out, -ceiling, ceiling)


# ---------------------------------------------------------------- mix bus

STEM_CHAIN = {
    #        hp     lp      gain  sc_amt  rev_wet  drive
    "kick":  (30,   None,   1.00, 0.0,    0.0,     1.6),
    "snare": (120,  None,   0.90, 0.0,    0.18,    1.2),
    "hat":   (350,  None,   0.55, 0.0,    0.08,    0.0),
    "perc":  (200,  None,   0.70, 0.0,    0.15,    0.0),
    "bass":  (35,   5000,   0.85, 0.65,   0.0,     1.8),
    "synth": (180,  None,   0.70, 0.40,   0.20,    0.0),
    "fx":    (80,   None,   0.80, 0.0,    0.25,    0.0),
    "loop":  (100,  None,   0.75, 0.35,   0.10,    0.0),
    "neural":(90,   None,   0.80, 0.45,   0.10,    0.0),
}


def mix_stems(stems: dict[str, np.ndarray]) -> np.ndarray:
    """Full mixdown: per-stem chains, kick-keyed sidechain, mastered bus."""
    if not stems:
        return np.zeros(SR, dtype=np.float32)
    length = max(len(s) for s in stems.values())
    kick = stems.get("kick", np.zeros(length))

    bus = np.zeros(length + SR)
    for name, y in stems.items():
        hp_f, lp_f, gain, sc_amt, rev_wet, drive = STEM_CHAIN.get(
            name, (60, None, 0.8, 0.0, 0.0, 0.0))
        x = np.asarray(y, dtype=np.float64)
        if hp_f:
            x = highpass(x, hp_f)
        if lp_f:
            x = lowpass(x, lp_f)
        if drive:
            x = saturate(x, drive)
        if sc_amt > 0 and len(kick):
            x = sidechain(x, kick, sc_amt)
        if rev_wet > 0:
            x = schroeder_reverb(x, wet=rev_wet)
        bus[: len(x)] += x * gain

    # master bus: glue saturation -> limiter -> headroom
    bus = saturate(bus, 1.15)
    peak = np.max(np.abs(bus)) or 1.0
    bus = bus / peak * 0.9
    bus = limiter(bus, ceiling=0.95)
    return bus.astype(np.float32)


# ---------------------------------------------------------------- mastering

def master_against_reference(target_wav: str | Path, reference_audio: str | Path,
                             out_wav: str | Path) -> bool:
    """Match the song's loudness/EQ character to the reference (Matchering).
    Returns True on success, False if matchering is unavailable or fails."""
    try:
        import matchering as mg
    except ImportError:
        return False
    try:
        mg.log(lambda *_: None)  # silence its logger
        mg.process(
            target=str(target_wav),
            reference=str(reference_audio),
            results=[mg.pcm16(str(out_wav))],
        )
        return Path(out_wav).is_file()
    except Exception:
        return False
