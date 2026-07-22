"""
The Freq — local server.

Run:  uvicorn app.main:app --reload
Then open http://127.0.0.1:8000

Supports multiple reference songs (uploaded files or URLs); one is
"active" at a time and drives matching + generation. URL ingestion
handles direct audio links out of the box, and uses yt-dlp for
streaming-site URLs if it's installed (pip install yt-dlp).
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import urllib.request
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import indexer, generator, data_sources, ml_classifier, preferences, neural, dataset_export
from .analysis import analyze_file
from .matcher import rank_library
from .structure import analyze_structure, render_spectrogram_png
from .prompt import parse_prompt, parse_intent

app = FastAPI(title="The Freq")

STATIC_DIR = Path(__file__).parent / "static"
MANAGED_LIB = Path.home() / ".samplematch" / "library"
SPEC_DIR = Path(tempfile.gettempdir()) / "samplematch_specs"
REF_DIR = Path.home() / ".samplematch" / "references"

# ---- reference registry (session-scoped) ----
# id -> {"fp": Fingerprint, "name": str, "structure": dict|None, "png": str|None}
_refs: dict[str, dict] = {}
_active: dict = {"id": None}


def _active_ref() -> dict | None:
    rid = _active["id"]
    return _refs.get(rid) if rid else None


def _ref_summary(rid: str) -> dict:
    r = _refs[rid]
    fp = r["fp"]
    return {
        "id": rid,
        "filename": r["name"],
        "active": rid == _active["id"],
        "tempo": round(fp.tempo, 1),
        "key": fp.key,
        "duration": round(fp.duration, 1),
        "brightness": round(fp.spectral_centroid, 0),
        "percussive_ratio": round(fp.percussive_ratio, 3),
        "onset_rate": round(fp.onset_rate, 2),
        "chroma": fp.chroma_mean,
        "sections": (r["structure"] or {}).get("sections"),
        "has_spectrogram": bool(r.get("png")),
    }


def _ingest_reference(tmp_path: str, name: str) -> dict:
    """Analyze a file and register it as a reference. Takes ownership of
    tmp_path: on success it's moved into REF_DIR (so it can be played
    back later); on failure it's deleted."""
    try:
        fp = analyze_file(tmp_path)
    except Exception as e:
        Path(tmp_path).unlink(missing_ok=True)
        raise HTTPException(422, f"Could not analyze '{name}': {e}")

    rid = uuid.uuid4().hex[:10]
    struct, png = None, None
    if fp.duration > 20.0:
        try:
            struct = analyze_structure(tmp_path)
            SPEC_DIR.mkdir(parents=True, exist_ok=True)
            png = str(SPEC_DIR / f"{rid}.png")
            render_spectrogram_png(struct["mel"], struct["sr"], struct["hop"],
                                   png, struct["sections"])
            struct.pop("mel", None)
        except Exception:
            struct, png = None, None

    # keep the audio for playback
    REF_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(tmp_path).suffix or ".wav"
    audio_path = REF_DIR / f"{rid}{suffix}"
    shutil.move(tmp_path, audio_path)

    _refs[rid] = {"fp": fp, "name": name, "structure": struct, "png": png,
                  "audio": str(audio_path)}
    _active["id"] = rid
    dataset_export.log_reference_structure(rid, name, fp, struct)
    return _ref_summary(rid)


def _download_url(url: str) -> tuple[str, str]:
    """Fetch audio from a URL. Returns (temp_path, display_name)."""
    if not url.lower().startswith(("http://", "https://")):
        raise HTTPException(400, "URL must start with http:// or https://")

    name = url.rstrip("/").split("/")[-1].split("?")[0] or "url_audio"
    direct_exts = (".wav", ".aiff", ".aif", ".flac", ".mp3", ".ogg", ".m4a")

    if name.lower().endswith(direct_exts):
        # direct audio file link
        suffix = Path(name).suffix
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "TheFreq/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                shutil.copyfileobj(resp, tmp)
        except Exception as e:
            Path(tmp.name).unlink(missing_ok=True)
            raise HTTPException(422, f"Download failed: {e}")
        finally:
            tmp.close()
        return tmp.name, name

    # not a direct file — use yt-dlp for streaming pages (bundled dependency)
    try:
        import yt_dlp
    except ImportError:
        raise HTTPException(
            422,
            "yt-dlp isn't installed in this environment. Run:"
            "  pip install yt-dlp   (or re-run the installer)"
        )
    import shutil as _sh
    have_ffmpeg = _sh.which("ffmpeg") is not None
    outdir = Path(tempfile.mkdtemp(prefix="samplematch_dl_"))
    opts = {
        # prefer m4a/mp3 streams so the file is readable even without ffmpeg
        "format": "bestaudio[ext=m4a]/bestaudio[ext=mp3]/bestaudio/best",
        "outtmpl": str(outdir / "%(title).120s.%(ext)s"),
        "quiet": True, "no_warnings": True, "noplaylist": True,
    }
    if have_ffmpeg:
        # normalize everything to wav for rock-solid analysis
        opts["postprocessors"] = [{
            "key": "FFmpegExtractAudio", "preferredcodec": "wav",
        }]
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
        files = sorted(outdir.iterdir(), key=lambda f: f.stat().st_size, reverse=True)
        if not files:
            raise RuntimeError("no file produced")
        return str(files[0]), info.get("title") or files[0].name
    except HTTPException:
        raise
    except Exception as e:
        hint = "" if have_ffmpeg else " (installing ffmpeg often fixes format issues: brew install ffmpeg)"
        raise HTTPException(422, f"Could not fetch audio from URL: {e}{hint}")


# ------------------------------------------------------------------ models

class IndexRequest(BaseModel):
    path: str


class MatchRequest(BaseModel):
    weights: dict | None = None
    limit: int = 50


class UrlRequest(BaseModel):
    url: str


class ConsoleRequest(BaseModel):
    text: str


class FeedbackRequest(BaseModel):
    idea: dict
    liked: bool


class FreesoundRequest(BaseModel):
    api_key: str
    query: str
    max_results: int = 20
    cc0_only: bool = False


class JamendoRequest(BaseModel):
    client_id: str
    query: str = ""
    tags: str = ""
    max_results: int = 10


class SelectRequest(BaseModel):
    id: str


class LoopRequest(BaseModel):
    bpm: float | None = None
    bars: int = 2
    density: float | None = None   # None = derive from reference
    swing: float = 0.0
    seed: int | None = None
    prompt: str | None = None


class SongRequest(BaseModel):
    bpm: float | None = None
    target_seconds: float = 180.0
    seed: int | None = None
    prompt: str | None = None
    mode: str = "samples"        # samples | hybrid


class NeuralRequest(BaseModel):
    prompt: str
    seconds: float = 20.0
    use_reference: bool = True
    seed: int | None = None


# ------------------------------------------------------------------ routes

@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/index")
def start_index(req: IndexRequest):
    root = Path(req.path).expanduser()
    if not root.is_dir():
        raise HTTPException(400, f"Not a directory: {root}")
    if indexer.status.snapshot()["running"]:
        raise HTTPException(409, "Indexing already in progress")
    threading.Thread(target=indexer.index_library, args=(root,), daemon=True).start()
    return {"started": True, "path": str(root)}


@app.get("/api/index/status")
def index_status():
    return {**indexer.status.snapshot(), **indexer.library_stats()}


@app.post("/api/library/upload")
async def upload_library_files(
    files: list[UploadFile] = File(...),
    paths: list[str] = Form(...),
):
    if len(files) != len(paths):
        raise HTTPException(400, "files/paths length mismatch")
    saved = 0
    for f, rel in zip(files, paths):
        rel_path = Path(rel.replace("\\", "/"))
        parts = [p for p in rel_path.parts if p not in ("..", "", "/", ".")]
        if not parts:
            continue
        dest = MANAGED_LIB.joinpath(*parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)
        saved += 1
    return {"saved": saved, "library_path": str(MANAGED_LIB)}


@app.post("/api/library/index-managed")
def index_managed():
    if not MANAGED_LIB.is_dir():
        raise HTTPException(400, "No dropped files yet")
    if indexer.status.snapshot()["running"]:
        raise HTTPException(409, "Indexing already in progress")
    threading.Thread(target=indexer.index_library, args=(MANAGED_LIB,), daemon=True).start()
    return {"started": True, "path": str(MANAGED_LIB)}


@app.get("/api/library/categories")
def categories():
    return indexer.category_stats()


# ---- references ----

@app.post("/api/reference")
async def upload_reference(file: UploadFile = File(...)):
    suffix = Path(file.filename or "ref.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    return _ingest_reference(tmp_path, file.filename or "reference")


@app.post("/api/reference/url")
def reference_from_url(req: UrlRequest):
    tmp_path, name = _download_url(req.url.strip())
    return _ingest_reference(tmp_path, name)


@app.get("/api/references")
def list_references():
    return {"references": [_ref_summary(rid) for rid in _refs]}


@app.post("/api/reference/select")
def select_reference(req: SelectRequest):
    if req.id not in _refs:
        raise HTTPException(404, "Unknown reference id")
    _active["id"] = req.id
    return _ref_summary(req.id)


@app.delete("/api/reference/{rid}")
def delete_reference(rid: str):
    r = _refs.pop(rid, None)
    if r is None:
        raise HTTPException(404, "Unknown reference id")
    if r.get("png"):
        Path(r["png"]).unlink(missing_ok=True)
    if r.get("audio"):
        Path(r["audio"]).unlink(missing_ok=True)
    if _active["id"] == rid:
        _active["id"] = next(iter(_refs), None)
    return {"deleted": rid, "active": _active["id"]}


@app.get("/api/reference/audio/{rid}")
def reference_audio(rid: str):
    r = _refs.get(rid)
    if not r or not r.get("audio") or not Path(r["audio"]).is_file():
        raise HTTPException(404, "Reference audio not found")
    return FileResponse(r["audio"])


@app.get("/api/reference/spectrogram")
def reference_spectrogram():
    r = _active_ref()
    if not r or not r.get("png") or not Path(r["png"]).is_file():
        raise HTTPException(404, "No spectrogram — activate a full song reference")
    return FileResponse(r["png"], media_type="image/png")


# ---- dataset export (Stage 0: prep for LoRA training) ----

class ExportRequest(BaseModel):
    include_library: bool = True
    include_generations: bool = True
    max_samples: int | None = None


@app.post("/api/dataset/export")
def export_dataset(req: ExportRequest):
    return dataset_export.export_dataset(
        req.include_library, req.include_generations, req.max_samples)


@app.get("/api/dataset/export/status")
def export_status():
    return dataset_export.export_status()


# ---- neural backend (Tier 1: pretrained MusicGen) ----

@app.get("/api/neural/status")
def neural_status():
    return neural.available()


@app.post("/api/generate/neural")
def generate_neural(req: NeuralRequest):
    st = neural.available()
    if not st["available"]:
        raise HTTPException(422, st["reason"])
    r = _active_ref()
    ref_audio = r.get("audio") if (r and req.use_reference) else None
    try:
        audio, sr, info = neural.generate(req.prompt, req.seconds, ref_audio, req.seed)
    except Exception as e:
        raise HTTPException(500, f"Neural generation failed: {e}")
    import librosa as _lr
    import soundfile as _sf
    y44 = _lr.resample(audio, orig_sr=sr, target_sr=44100)
    generator.OUT_DIR.mkdir(parents=True, exist_ok=True)
    import time as _t
    out = generator.OUT_DIR / f"neural_{int(_t.time())}.wav"
    _sf.write(out, y44, 44100)
    rec = {"type": "neural", "file": str(out), "seed": req.seed,
           "bpm": r["fp"].tempo if r else 0.0,
           "duration_sec": round(len(y44) / 44100, 1),
           "prompt": req.prompt, **info,
           "url": f"/api/generated/{out.name}"}
    import json as _json
    with open(generator.DATASET, "a") as f:
        f.write(_json.dumps({**rec, "created": _t.time()}) + "\n")
    return rec


# ---- preference feedback (real-time learning) ----

@app.post("/api/feedback")
def feedback(req: FeedbackRequest):
    result = preferences.record(req.idea, req.liked)
    return {**result, **preferences.stats()}


# ---- learned classifier ----

@app.post("/api/ml/train")
def ml_train():
    return ml_classifier.train()


@app.get("/api/ml/status")
def ml_status():
    return ml_classifier.status()


@app.post("/api/ml/apply")
def ml_apply():
    return ml_classifier.apply_to_library()


# ---- data acquisition (licensed sources) ----

@app.get("/api/data/datasets")
def open_datasets():
    return {"datasets": data_sources.OPEN_DATASETS,
            "ledger": data_sources.ledger_stats()}


@app.post("/api/data/freesound")
def fetch_freesound(req: FreesoundRequest):
    try:
        result = data_sources.freesound_fetch(
            req.api_key, req.query, req.max_results, req.cc0_only)
    except Exception as e:
        raise HTTPException(422, f"Freesound fetch failed: {e}")
    # index what we just acquired
    if result["saved"] and not indexer.status.snapshot()["running"]:
        threading.Thread(target=indexer.index_library,
                         args=(Path(result["dir"]),), daemon=True).start()
    return result


@app.post("/api/data/jamendo")
def fetch_jamendo(req: JamendoRequest):
    try:
        result = data_sources.jamendo_fetch(
            req.client_id, req.query, req.tags, req.max_results)
    except Exception as e:
        raise HTTPException(422, f"Jamendo fetch failed: {e}")
    if result["saved"] and not indexer.status.snapshot()["running"]:
        threading.Thread(target=indexer.index_library,
                         args=(Path(result["dir"]),), daemon=True).start()
    return result


# ---- prompt console ----

@app.post("/api/prompt/plan")
def prompt_plan(req: ConsoleRequest):
    """Interpret a console prompt into an action plan. The UI executes it."""
    if not req.text.strip():
        raise HTTPException(400, "Empty prompt")
    return parse_intent(req.text)


# ---- matching & generation ----

@app.post("/api/match")
def match(req: MatchRequest):
    r = _active_ref()
    if r is None:
        raise HTTPException(400, "Add a reference song first")
    samples = indexer.load_all_samples()
    if not samples:
        raise HTTPException(400, "Library is empty — index your samples first")
    results = rank_library(r["fp"], samples, req.weights, req.limit)
    return {"reference": r["name"], "results": results}


@app.post("/api/generate/loop")
def generate_loop(req: LoopRequest):
    samples = indexer.load_all_samples()
    if not samples:
        raise HTTPException(400, "Library is empty — index your samples first")
    r = _active_ref()
    params = {"bpm": req.bpm, "bars": req.bars, "density": req.density,
              "swing": req.swing, "seed": req.seed, "tone_bias": 0.0,
              "tempo_scale": 1.0}
    # density slider untouched -> follow the reference
    interpreted = None
    if req.prompt and req.prompt.strip():
        parsed = parse_prompt(req.prompt)
        interpreted = parsed.pop("interpreted")
        parsed.pop("target_seconds", None)
        parsed.pop("energy", None)
        params.update(parsed)   # prompt wins over sliders
    try:
        rec = generator.render_loop(samples, r["fp"] if r else None, **params)
    except ValueError as e:
        raise HTTPException(400, str(e))
    rec["url"] = f"/api/generated/{Path(rec['file']).name}"
    if interpreted:
        rec["interpreted"] = interpreted
    return rec


@app.post("/api/generate/song")
def generate_song(req: SongRequest):
    samples = indexer.load_all_samples()
    if not samples:
        raise HTTPException(400, "Library is empty — index your samples first")
    r = _active_ref()
    neural_bed = None
    if req.mode == "hybrid":
        st = neural.available()
        if not st["available"]:
            raise HTTPException(422, st["reason"])
        bed_prompt = (req.prompt or "").strip() or "melodic instrumental bed, warm, textured"
        try:
            audio, sr, _info = neural.generate(
                bed_prompt, seconds=16.0,
                reference_audio=r.get("audio") if r else None, seed=req.seed)
            import librosa as _lr
            neural_bed = _lr.resample(audio, orig_sr=sr, target_sr=44100)
        except Exception as e:
            raise HTTPException(500, f"Neural bed generation failed: {e}")
    params = {"bpm": req.bpm, "target_seconds": req.target_seconds,
              "seed": req.seed, "tone_bias": 0.0, "tempo_scale": 1.0,
              "neural_bed": neural_bed}
    interpreted = None
    if req.prompt and req.prompt.strip():
        parsed = parse_prompt(req.prompt)
        interpreted = parsed.pop("interpreted")
        for k in ("bars", "density", "swing", "energy"):
            parsed.pop(k, None)   # loop-only / not yet used for songs
        params.update(parsed)
    try:
        rec = generator.render_song(
            samples, r["fp"] if r else None, r.get("structure") if r else None,
            ref_audio=r.get("audio") if r else None, **params)
    except ValueError as e:
        raise HTTPException(400, str(e))
    rec["url"] = f"/api/generated/{Path(rec['file']).name}"
    if rec.get("mastered_file"):
        rec["mastered_url"] = f"/api/generated/{Path(rec['mastered_file']).name}"
    if interpreted:
        rec["interpreted"] = interpreted
    return rec


@app.get("/api/generated/{name}")
def serve_generated(name: str):
    f = (generator.OUT_DIR / name).resolve()
    if generator.OUT_DIR.resolve() not in f.parents or not f.is_file():
        raise HTTPException(404, "Not found")
    return FileResponse(f)


@app.get("/api/audio/{sample_id}")
def stream_sample(sample_id: int):
    conn = indexer.get_db()
    try:
        row = conn.execute("SELECT path FROM samples WHERE id = ?", (sample_id,)).fetchone()
    finally:
        conn.close()
    if not row or not Path(row["path"]).is_file():
        raise HTTPException(404, "Sample not found")
    return FileResponse(row["path"])


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
