"""
Audio analysis engine.

Extracts a compact "sonic fingerprint" from any audio file. The same
fingerprint is used for library samples and for the dropped reference
song, so matching is a straight vector comparison plus musical rules
(tempo/key compatibility).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import librosa

# Analysis settings — tweak here, not inline.
SR = 22050              # analysis sample rate (fast, plenty for features)
MAX_DURATION = 120.0    # cap analysis at 2 min of audio (enough for a song's character)
N_MFCC = 13

KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Schmuckler key profiles
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass
class Fingerprint:
    duration: float
    tempo: float
    key: str            # e.g. "A minor"
    key_index: int      # 0-11 pitch class of tonic
    key_mode: str       # "major" | "minor"
    # Timbre / energy descriptors (scalars, roughly normalized later)
    spectral_centroid: float    # brightness
    spectral_bandwidth: float
    spectral_rolloff: float
    spectral_flatness: float    # noisiness vs tonality
    zero_crossing_rate: float
    rms: float                  # loudness/energy
    onset_rate: float           # events per second (percussiveness / busyness)
    percussive_ratio: float     # HPSS energy split: 1.0 = pure drums, 0.0 = pure tone
    # Vectors
    mfcc_mean: list[float]      # timbral shape
    mfcc_std: list[float]
    chroma_mean: list[float]    # harmonic content

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(s: str) -> "Fingerprint":
        return Fingerprint(**json.loads(s))

    def feature_vector(self) -> np.ndarray:
        """Timbre vector used for cosine similarity (key/tempo handled separately)."""
        scalars = np.array([
            self.spectral_centroid / 5000.0,
            self.spectral_bandwidth / 5000.0,
            self.spectral_rolloff / 10000.0,
            self.spectral_flatness,
            self.zero_crossing_rate,
            self.rms,
            min(self.onset_rate / 10.0, 1.0),
            self.percussive_ratio,
        ])
        return np.concatenate([scalars, np.array(self.mfcc_mean) / 100.0])


def _estimate_key(chroma_mean: np.ndarray) -> tuple[int, str]:
    best_score, best = -np.inf, (0, "major")
    for shift in range(12):
        rotated = np.roll(chroma_mean, -shift)
        for mode, profile in (("major", _MAJOR_PROFILE), ("minor", _MINOR_PROFILE)):
            score = np.corrcoef(rotated, profile)[0, 1]
            if score > best_score:
                best_score, best = score, (shift, mode)
    return best


def analyze_file(path: str | Path) -> Fingerprint:
    """Extract a fingerprint from an audio file. Raises on unreadable files."""
    y, sr = librosa.load(str(path), sr=SR, mono=True, duration=MAX_DURATION)
    if y.size == 0:
        raise ValueError(f"Empty or unreadable audio: {path}")

    duration = float(librosa.get_duration(y=y, sr=sr))

    # Tempo & onsets
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo = float(np.atleast_1d(librosa.beat.tempo(onset_envelope=onset_env, sr=sr))[0])
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
    onset_rate = float(len(onsets) / duration) if duration > 0 else 0.0

    # Harmonic/percussive split
    y_harm, y_perc = librosa.effects.hpss(y)
    e_h, e_p = float(np.sum(y_harm**2)), float(np.sum(y_perc**2))
    percussive_ratio = e_p / (e_h + e_p) if (e_h + e_p) > 0 else 0.0

    # Spectral descriptors
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    rms = float(np.mean(librosa.feature.rms(y=y)))

    # Timbre & harmony vectors
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    chroma_norm = chroma_mean / (np.max(chroma_mean) or 1.0)

    key_index, key_mode = _estimate_key(chroma_mean)
    key = f"{KEY_NAMES[key_index]} {key_mode}"

    return Fingerprint(
        duration=duration,
        tempo=tempo,
        key=key,
        key_index=key_index,
        key_mode=key_mode,
        spectral_centroid=centroid,
        spectral_bandwidth=bandwidth,
        spectral_rolloff=rolloff,
        spectral_flatness=flatness,
        zero_crossing_rate=zcr,
        rms=rms,
        onset_rate=onset_rate,
        percussive_ratio=percussive_ratio,
        mfcc_mean=[float(x) for x in np.mean(mfcc, axis=1)],
        mfcc_std=[float(x) for x in np.std(mfcc, axis=1)],
        chroma_mean=[float(x) for x in chroma_norm],
    )
