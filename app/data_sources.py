"""
Training-data acquisition — licensed sources only.

Three lanes, all with license tracking:

1. Freesound API (freesound.org) — hundreds of thousands of CC-licensed
   one-shots, loops, and field recordings. Free API key required:
   https://freesound.org/apiv2/apply/
   We filter to CC0 / CC-BY by default (trainable + commercially usable
   with attribution).

2. Jamendo API (developer.jamendo.com) — full-length CC-licensed music,
   ideal as reference-song material. Free client_id required.

3. Curated open research datasets — big, established, properly licensed
   corpora you download once (links + licenses listed below).

Every file acquired through this module gets a row in
~/.samplematch/licenses.jsonl: source, URL, author, license, and the
local path. That ledger is what makes a future trained model auditable.

Synthetic data lane: rather than scraping models' outputs, generate your
own locally with open-weight models (e.g. Meta's MusicGen or Stability's
Stable Audio Open) and feed the results through the indexer — see
README. Your own dataset.jsonl (every loop/song this app generates) is
already synthetic training data you fully own.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATA_DIR = Path.home() / ".samplematch" / "acquired"
LEDGER = Path.home() / ".samplematch" / "licenses.jsonl"

SAFE_LICENSES = {
    "Creative Commons 0", "CC0", "cc0",
    "Attribution", "CC-BY", "by",
}

# Established open datasets — downloaded manually or via the helper.
OPEN_DATASETS = [
    {
        "name": "FMA (Free Music Archive)",
        "what": "106k full tracks, all Creative Commons; small subset is 8GB",
        "license": "CC (per-track, metadata included)",
        "url": "https://github.com/mdeff/fma",
    },
    {
        "name": "MTG-Jamendo",
        "what": "55k full CC tracks with genre/mood/instrument tags",
        "license": "CC (per-track)",
        "url": "https://mtg.github.io/mtg-jamendo-dataset/",
    },
    {
        "name": "NSynth",
        "what": "305k single-note instrument samples (great one-shot corpus)",
        "license": "CC-BY 4.0",
        "url": "https://magenta.tensorflow.org/datasets/nsynth",
    },
    {
        "name": "MUSDB18-HQ",
        "what": "150 songs with isolated stems (drums/bass/vocals/other)",
        "license": "research use — check terms before commercial training",
        "url": "https://sigsep.github.io/datasets/musdb.html",
    },
    {
        "name": "Groove MIDI + audio (Magenta)",
        "what": "13.6 hours of human drumming, aligned MIDI+audio",
        "license": "CC-BY 4.0",
        "url": "https://magenta.tensorflow.org/datasets/groove",
    },
]


def _log_license(entries: list[dict]) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "TheFreq/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "TheFreq/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        f.write(resp.read())


# ------------------------------------------------------------- Freesound

def freesound_fetch(api_key: str, query: str, max_results: int = 20,
                    cc0_only: bool = False) -> dict:
    """Search Freesound and download CC-licensed results into the library."""
    licenses = '"Creative Commons 0"' if cc0_only else \
               '("Creative Commons 0" OR "Attribution")'
    params = urllib.parse.urlencode({
        "query": query,
        "filter": f"license:{licenses} duration:[0.05 TO 30]",
        "fields": "id,name,previews,license,username,url,duration",
        "page_size": min(max_results, 50),
        "token": api_key,
    })
    data = _get_json(f"https://freesound.org/apiv2/search/text/?{params}")

    outdir = DATA_DIR / "freesound" / query.replace(" ", "_")[:40]
    saved, ledger = [], []
    for item in data.get("results", [])[:max_results]:
        preview = (item.get("previews") or {}).get("preview-hq-mp3") \
                  or (item.get("previews") or {}).get("preview-lq-mp3")
        if not preview:
            continue
        safe = "".join(c for c in item["name"] if c.isalnum() or c in " ._-")[:60]
        dest = outdir / f"{item['id']}_{safe}.mp3"
        try:
            _download(preview, dest)
        except Exception:
            continue
        saved.append(str(dest))
        ledger.append({
            "source": "freesound", "id": item["id"], "path": str(dest),
            "author": item.get("username"), "license": item.get("license"),
            "url": item.get("url"), "query": query, "acquired": time.time(),
        })
    _log_license(ledger)
    return {"saved": len(saved), "dir": str(outdir),
            "note": "CC-BY files require crediting the author — ledger has names."}


# ------------------------------------------------------------- Jamendo

def jamendo_fetch(client_id: str, query: str = "", tags: str = "",
                  max_results: int = 10) -> dict:
    """Download CC-licensed full tracks from Jamendo (reference material)."""
    params = {
        "client_id": client_id, "format": "json",
        "limit": min(max_results, 50), "include": "licenses",
        "audioformat": "mp32",
    }
    if query:
        params["namesearch"] = query
    if tags:
        params["tags"] = tags
    url = "https://api.jamendo.com/v3.0/tracks/?" + urllib.parse.urlencode(params)
    data = _get_json(url)

    outdir = DATA_DIR / "jamendo" / (query or tags or "misc").replace(" ", "_")[:40]
    saved, ledger = [], []
    for tr in data.get("results", []):
        audio = tr.get("audiodownload") or tr.get("audio")
        if not audio:
            continue
        safe = "".join(c for c in tr.get("name", "track") if c.isalnum() or c in " ._-")[:60]
        dest = outdir / f"{tr['id']}_{safe}.mp3"
        try:
            _download(audio, dest)
        except Exception:
            continue
        saved.append(str(dest))
        ledger.append({
            "source": "jamendo", "id": tr["id"], "path": str(dest),
            "author": tr.get("artist_name"),
            "license": tr.get("license_ccurl") or "CC (see track page)",
            "url": tr.get("shareurl"), "query": query or tags,
            "acquired": time.time(),
        })
    _log_license(ledger)
    return {"saved": len(saved), "dir": str(outdir),
            "note": "Jamendo tracks are CC-licensed; ledger records each URL."}


def ledger_stats() -> dict:
    if not LEDGER.is_file():
        return {"total": 0, "by_source": {}}
    by: dict[str, int] = {}
    total = 0
    with open(LEDGER) as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += 1
            by[e.get("source", "?")] = by.get(e.get("source", "?"), 0) + 1
    return {"total": total, "by_source": by}
