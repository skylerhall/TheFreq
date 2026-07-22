"""
Song structure analysis from the spectrogram.

Segments a full song into sections using a self-similarity novelty curve
over its mel spectrogram (the classic music-structure technique), then
labels each section by relative energy (low/mid/high). The result is an
"arrangement profile" the generator uses to shape new songs — so a
dropped reference doesn't just pick samples, it dictates the song's arc.

Also renders the mel spectrogram to a PNG for the UI.

Scaling seam: this module is where a neural model slots in later — e.g.
a CNN over spectrogram patches predicting section labels (verse/hook/
bridge), or embeddings per segment. The generator only consumes the
`sections` list, so swapping the segmenter never touches anything else.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import librosa

SR = 22050


def analyze_structure(path: str | Path, max_duration: float = 300.0) -> dict:
    y, sr = librosa.load(str(path), sr=SR, mono=True, duration=max_duration)
    duration = float(librosa.get_duration(y=y, sr=sr))

    hop = 512
    mel = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=hop, n_mels=64)
    log_mel = librosa.power_to_db(mel, ref=np.max)

    # beat-synchronous features keep segmentation musical
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop)
    if len(beats) < 8:  # too short / no beat — single section
        return {
            "duration": duration,
            "sections": [{"start": 0.0, "end": duration, "energy": "mid", "level": 0.5}],
            "mel": log_mel, "sr": sr, "hop": hop,
        }
    sync = librosa.util.sync(log_mel, beats, aggregate=np.median)

    # novelty via checkerboard kernel on the self-similarity matrix
    rec = librosa.segment.recurrence_matrix(sync, mode="affinity", sym=True)
    novelty = np.sum(np.abs(np.diff(rec, axis=1)), axis=0)
    novelty = novelty / (np.max(novelty) or 1.0)

    # pick boundaries: peaks in novelty, min section ~8 beats
    peaks = librosa.util.peak_pick(
        novelty, pre_max=8, post_max=8, pre_avg=8, post_avg=8, delta=0.08, wait=8
    )
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=hop)
    bounds = [0.0] + [float(beat_times[min(p, len(beat_times) - 1)]) for p in peaks] + [duration]
    bounds = sorted(set(round(b, 2) for b in bounds))

    # energy label per section from RMS
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
    lo, hi = np.percentile(rms, 25), np.percentile(rms, 75)

    sections = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 2.0:
            continue
        mask = (rms_times >= a) & (rms_times < b)
        level = float(np.mean(rms[mask])) if mask.any() else float(np.mean(rms))
        label = "low" if level < lo else ("high" if level > hi else "mid")
        rng = float(np.max(rms) - np.min(rms)) or 1.0
        sections.append({
            "start": a, "end": b, "energy": label,
            "level": round((level - float(np.min(rms))) / rng, 3),
        })
    if not sections:
        sections = [{"start": 0.0, "end": duration, "energy": "mid", "level": 0.5}]

    return {"duration": duration, "tempo": float(np.atleast_1d(tempo)[0]),
            "sections": sections, "mel": log_mel, "sr": sr, "hop": hop}


def render_spectrogram_png(mel: np.ndarray, sr: int, hop: int, out_path: str | Path,
                           sections: list[dict] | None = None) -> None:
    """Save the mel spectrogram (with section boundaries) as a PNG for the UI."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 2.6), dpi=110)
    librosa.display.specshow(mel, sr=sr, hop_length=hop, x_axis="time",
                             y_axis="mel", ax=ax, cmap="magma")
    if sections:
        for s in sections[1:]:
            ax.axvline(s["start"], color="#5FB7A5", lw=1.2, alpha=0.9)
    ax.set(title=None, xlabel=None, ylabel=None)
    ax.tick_params(colors="#9A9890", labelsize=7)
    fig.patch.set_facecolor("#17181C")
    ax.set_facecolor("#17181C")
    plt.tight_layout(pad=0.4)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
