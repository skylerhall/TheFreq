"""
Dataset export (Stage 0) — builds the corpus a LoRA training run consumes.

Pulls from three sources already in the app:

  1. Your indexed library    — every sample, captioned from its own
                               fingerprint + classification (e.g.
                               "punchy analog kick drum, dark, 110 bpm")
  2. Your generated songs    — dataset.jsonl records, captioned from
                               their arrangement + prompt + reference key/
                               tempo (e.g. "moody halftime hip-hop beat
                               in A minor, 140 bpm, sparse into busy")
  3. Reference structure     — every reference you've analyzed contributes
                               its section arc (level sequence + timings)
                               as a separate JSON alongside the audio, so
                               a future Stage-1 arrangement model can
                               train on real section-transition data
                               without re-deriving it from raw audio.

Output layout (HF-datasets friendly):

  ~/.samplematch/export/
    audio/<id>.wav
    captions.jsonl          # {"file": "audio/<id>.wav", "text": "..."}
    structure.jsonl         # {"file": ..., "sections": [...]} (references only)
    manifest.json           # counts, license summary, export time

Nothing here trains anything — this only prepares data. Training runs
on a rented/owned CUDA GPU using train/train_lora.py (see train/README.md).
"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path

from . import indexer, generator
from .analysis import Fingerprint

EXPORT_DIR = Path.home() / ".samplematch" / "export"
LICENSE_LEDGER = Path.home() / ".samplematch" / "licenses.jsonl"
REF_STRUCTURE_LOG = Path.home() / ".samplematch" / "reference_structures.jsonl"

MIN_CLIP_SEC = 1.0
MAX_CLIP_SEC = 30.0   # MusicGen's native context — no point exporting longer


def _license_map() -> dict[str, dict]:
    """path -> {license, author, source} for anything acquired via data_sources."""
    m = {}
    if LICENSE_LEDGER.is_file():
        with open(LICENSE_LEDGER) as f:
            for line in f:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                m[e.get("path")] = e
    return m


def caption_sample(fp: Fingerprint, category: str, folder: str) -> str:
    """Short natural-language caption from fingerprint + classification —
    this is the text MusicGen's text encoder conditions on."""
    bits = []
    # tone descriptor from spectral centroid
    if fp.spectral_centroid < 800:
        bits.append("deep")
    elif fp.spectral_centroid < 2500:
        bits.append("warm")
    elif fp.spectral_centroid > 6000:
        bits.append("bright")
    if fp.percussive_ratio > 0.7:
        bits.append("punchy")
    elif fp.percussive_ratio < 0.2:
        bits.append("sustained")
    role_word = {
        "kick": "kick drum", "snare": "snare drum", "hat": "hi-hat",
        "perc": "percussion hit", "bass": "bass sound", "synth": "synth sound",
        "fx": "sound effect", "vocal": "vocal sample", "loop": "musical loop",
    }.get(category, category)
    desc = " ".join(bits + [role_word]) if bits else role_word
    tail = []
    if fp.tempo > 30:
        tail.append(f"{round(fp.tempo)} bpm")
    if category in ("bass", "synth", "loop") and fp.key:
        tail.append(f"in {fp.key}")
    return desc + (", " + ", ".join(tail) if tail else "")


def caption_song(record: dict) -> str:
    """Caption a generated song from its own metadata."""
    bits = []
    if record.get("tone_bias", 0) < -0.3:
        bits.append("dark")
    elif record.get("tone_bias", 0) > 0.3:
        bits.append("bright")
    bpm = record.get("bpm")
    if bpm:
        bits.append(f"{round(bpm)} bpm")
    prog = record.get("progression")
    if prog:
        bits.append("with chord movement")
    arc = record.get("arrangement") or []
    if arc:
        levels = [s.get("level", 0.5) for s in arc]
        if max(levels) - min(levels) > 0.4:
            bits.append("dynamic arrangement building in energy")
        else:
            bits.append("steady groove")
    return "instrumental track, " + ", ".join(bits) if bits else "instrumental track"


def export_dataset(include_library: bool = True, include_generations: bool = True,
                   max_samples: int | None = None) -> dict:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    audio_dir = EXPORT_DIR / "audio"
    audio_dir.mkdir(exist_ok=True)

    captions_path = EXPORT_DIR / "captions.jsonl"
    structure_path = EXPORT_DIR / "structure.jsonl"
    lic_map = _license_map()

    n_written, n_licensed, n_own = 0, 0, 0
    cap_f = open(captions_path, "w")
    struct_f = open(structure_path, "w")

    try:
        if include_library:
            for s in indexer.load_all_samples():
                if max_samples and n_written >= max_samples:
                    break
                fp = s["fp"]
                if not (MIN_CLIP_SEC <= fp.duration <= MAX_CLIP_SEC):
                    continue
                cat = s.get("category") or "sound"
                if cat == "song":
                    continue  # full songs handled as reference structure below
                src_path = Path(s["path"])
                if not src_path.is_file():
                    continue
                clip_id = uuid.uuid4().hex[:12]
                dest = audio_dir / f"{clip_id}{src_path.suffix.lower()}"
                shutil.copy2(src_path, dest)
                caption = caption_sample(fp, cat, s.get("folder", ""))
                lic = lic_map.get(s["path"])
                cap_f.write(json.dumps({
                    "file": f"audio/{dest.name}", "text": caption,
                    "category": cat, "duration": fp.duration,
                    "license": lic.get("license") if lic else "personal-library",
                    "author": lic.get("author") if lic else None,
                }) + "\n")
                n_written += 1
                n_licensed += bool(lic)
                n_own += not lic

        if include_generations and generator.DATASET.is_file():
            with open(generator.DATASET) as f:
                for line in f:
                    if max_samples and n_written >= max_samples:
                        break
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("type") != "song":
                        continue
                    src_path = Path(rec.get("file", ""))
                    if not src_path.is_file():
                        continue
                    clip_id = uuid.uuid4().hex[:12]
                    dest = audio_dir / f"{clip_id}.wav"
                    shutil.copy2(src_path, dest)
                    cap_f.write(json.dumps({
                        "file": f"audio/{dest.name}", "text": caption_song(rec),
                        "category": "song", "duration": rec.get("duration_sec"),
                        "license": "self-generated", "author": "you",
                    }) + "\n")
                    n_written += 1
                    n_own += 1

        # reference structures: Stage-1 on-ramp, independent of clip export above
        n_struct = 0
        if REF_STRUCTURE_LOG.is_file():
            with open(REF_STRUCTURE_LOG) as f:
                for line in f:
                    struct_f.write(line if line.endswith("\n") else line + "\n")
                    n_struct += 1
    finally:
        cap_f.close()
        struct_f.close()

    manifest = {
        "exported_at": time.time(),
        "clips": n_written,
        "licensed_third_party": n_licensed,
        "own_or_personal": n_own,
        "structure_records": n_struct,
        "note": ("Personal-library clips are captioned from your own audio "
                 "for personal-use training only — this export does not "
                 "grant redistribution rights for any licensed material it "
                 "includes; see captions.jsonl 'license'/'author' per clip."),
    }
    (EXPORT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def log_reference_structure(ref_id: str, name: str, fp: Fingerprint,
                            structure: dict | None) -> None:
    """Called when a reference is ingested — feeds the Stage-1 structure
    corpus regardless of whether that reference is ever exported as audio."""
    if not structure or not structure.get("sections"):
        return
    REF_STRUCTURE_LOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "ref_id": ref_id, "name": name, "tempo": fp.tempo, "key": fp.key,
        "duration": fp.duration,
        "sections": [{"start": s["start"], "end": s["end"],
                     "level": s.get("level", 0.5)} for s in structure["sections"]],
        "logged_at": time.time(),
    }
    with open(REF_STRUCTURE_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")


def export_status() -> dict:
    manifest_path = EXPORT_DIR / "manifest.json"
    if not manifest_path.is_file():
        return {"exported": False}
    try:
        return {"exported": True, **json.loads(manifest_path.read_text())}
    except Exception:
        return {"exported": False}
