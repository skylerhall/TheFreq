# The Freq

*Neural Bass-Music Engine* — reference-driven sample pipeline: **classify → match → generate**.

(Formerly named The Freq — app data still lives at `~/.samplematch` for continuity.)

- Indexes your library and auto-classifies every file (kick / snare /
  hat / perc / bass / synth / loop / song) with key + tempo metadata.
- Drop a full song: you get its BPM, key, harmonic profile, mel
  spectrogram, and detected section structure (self-similarity
  segmentation) — plus your samples ranked by fit.
- Generate drum loops from your own one-shots: structured randomization
  (anchored kicks, backbeat snares with ghosts, density/swing controls),
  reproducible by seed, biased toward the reference's timbre.
- Generate ~3-minute song ideas whose arrangement arc follows the
  reference song's detected structure, layering bass and synth motifs
  in compatible keys.
- Every generated loop/song is logged to `~/.samplematch/dataset.jsonl`
  as a (pattern, kit, arrangement) record — the training dataset for
  future generative models.

## Install (macOS, one click)

Double-click **Install The Freq.command**. If macOS blocks it
(unidentified developer), right-click it → Open → Open. The installer
sets up a private Python environment, creates **The Freq.app** in
/Applications, and launches it. From then on it's a normal app —
Spotlight, Launchpad, Dock. Re-run the installer any time to update.

Requires Python 3.10–3.12 (the installer offers to install 3.12 via
Homebrew if missing).

## Quick start (manual / other platforms)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000

1. Paste the path to your sample library folder → **Index library**.
   First pass fingerprints every file (a few files/sec); re-runs are
   incremental and only touch new or changed files.
2. Drag reference songs onto the drop zone — multiple at once is fine —
   or paste a link. Direct audio URLs (.mp3/.wav/etc.) and streaming
   pages (YouTube, SoundCloud, Bandcamp, and anything else yt-dlp
   supports) both work out of the box. With ffmpeg installed, fetched
   audio is normalized to WAV for the most reliable analysis. Only
   fetch content you have rights to use — many platforms' terms
   prohibit downloading. Each
   reference becomes a chip; click a chip to make it the active
   reference driving matches and generation, × to remove it. You get an instant readout
   (BPM, key, brightness, percussiveness, harmonic profile).
3. Matches appear ranked. Adjust the Timbre / Key / Tempo weights and
   **Re-rank** to bias the results — no re-analysis needed.
4. Hit ▶ on any row to preview the sample in the browser.

MP3/M4A decoding requires ffmpeg on your PATH (`brew install ffmpeg` /
`apt install ffmpeg`). WAV/AIFF/FLAC work out of the box.

## Deploying to Railway (cloud, multi-user)

This is optional — the app is a full local desktop tool by default (see
Install above). Deploy to Railway if you want a shared instance
reachable from a browser instead.

**Read this first — what changes in the cloud:**
- The "index by folder path" field won't work (there's no local
  filesystem to point at). Use the drag-and-drop library upload instead
  — it works identically over the network.
- Storage is ephemeral without a volume. Add one in Railway (Settings →
  Volumes, mount at `/data`) and set the `DATA_DIR=/data` environment
  variable, or your library/generations vanish on every redeploy.
- The neural backend (MusicGen) is excluded from the Docker build by
  default — it's large and RAM-hungry for typical Railway plans. Samples
  mode works fully without it.

**Push to GitHub:**
```bash
cd thefreq
git init
git add .
git commit -m "The Freq"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

**Deploy on Railway:**
1. railway.app → New Project → Deploy from GitHub repo → select the repo.
   Railway detects `Dockerfile` and `railway.json` automatically.
2. Settings → Volumes → add a volume mounted at `/data`.
3. Variables → add `DATA_DIR` = `/data`.
4. Deploy. Railway assigns a public URL and injects `PORT` automatically
   — `server.py` reads it, no config needed there.

Files involved: `Dockerfile` (build), `railway.json` (Railway config),
`server.py` (cloud entrypoint — binds `0.0.0.0:$PORT`, no browser
auto-open, unlike the desktop `launcher.py`), `app/paths.py` (resolves
`DATA_DIR` if set, else falls back to `~/.samplematch` for local use).

## Learned classifier

The sidebar's "Learned classifier" panel trains a model on your own
library, no labeling required: files whose names/folders identify them
("808_kick.wav") become trusted training data; a gradient-boosted
classifier learns the audio features behind those labels; "Apply to
unlabeled" then re-sorts every ambiguously-named sample. Training takes
seconds and reports held-out accuracy per class — retrain as your
library grows. Once trained, the model also runs automatically during
indexing for new unnamed files. Needs at least 12 keyword-labeled
samples in 2+ categories (fetching a few Freesound queries gets you
there instantly). Model: ~/.samplematch/models/classifier.joblib

## Getting training data (the legal way)

The Data sources panel acquires audio with licenses that permit reuse,
and logs every file to ~/.samplematch/licenses.jsonl (source, author,
license, URL) so a future trained model is auditable:

- **Freesound** — CC0/CC-BY one-shots, loops, textures. Free API key:
  https://freesound.org/apiv2/apply/ . CC-BY requires crediting authors
  (names are in the ledger).
- **Jamendo** — full-length CC music, good reference-track material.
  Free client_id: https://developer.jamendo.com/
- **Open datasets** — FMA, MTG-Jamendo, NSynth, Groove, MUSDB18 (links
  in-app). Download, then point the indexer at the folder.
- **Synthetic data you own** — every loop/song this app generates is
  logged to dataset.jsonl with full pattern + arrangement metadata.
  You can also generate audio locally with open-weight models like
  MusicGen or Stable Audio Open and index the results.

Deliberately not included: scrapers for Deezer, Bandcamp, SoundCloud,
Spotify, etc. Bulk-downloading commercial music for training violates
those platforms' terms and copyright; a model trained on it would be
legally radioactive. The sources above get you to large scale cleanly.

## Prompting the generator

The Generate panel has a prompt box that overrides the sliders. It's a
transparent rule-based interpreter (app/prompt.py) and the UI echoes
back exactly what it understood, so you can iterate on wording.
Vocabulary: tempo ("140 bpm", "halftime", "doubletime", "slow", "fast"),
density ("sparse"/"minimal" vs "busy"/"dense"), swing ("heavy swing",
"slight swing", "straight"), length ("4 bars", "2 minutes", "short",
"long"), tone ("dark"/"warm"/"lo-fi" vs "bright"/"crisp" — biases which
samples get picked), energy ("chill" vs "hard"/"driving"), and
"seed 12345" for reproducibility. Swapping in an LLM later means
replacing one function that returns the same dict.

## Stage 0: training your own LoRA adapter

The sidebar's **Neural training** panel exports your library + generated
songs into a captioned dataset (~/.samplematch/export/) — captions are
derived automatically from each sample's fingerprint/classification, or
from a song's arrangement/tone for generations. Every reference you've
ever analyzed also contributes its section-energy arc to
structure.jsonl, an on-ramp for a future Stage-1 arrangement model.

Training itself runs on a CUDA GPU (rented — RunPod/Lambda/Vast, a few
dollars/hour — or the hardware you're buying), not on your Mac. Full
walkthrough in train/README.md: export → copy to the GPU box → run
train/train_lora.py (LoRA via peft, ~1-4 hours for a few hundred clips)
→ copy the resulting adapter into
~/.samplematch/models/lora_adapter/. The app detects and loads it
automatically — Hybrid and Neural modes will use your adapted model
with no further setup.

Honest scope: this adapts MusicGen's *style* to sound like your library
(better on-brand beds for hybrid mode). It does not teach it to compose
multi-section songs — that ceiling is architectural, not a training
issue. Full-song composition stays with the sample engine's arrangement
logic; see train/README.md for the longer-term path if you want to
build past this later.

## Neural generation (Tier 1)

Optional MusicGen backend (`pip install -r requirements-neural.txt`, or
say yes in the installer — ~3 GB with weights, first generation
downloads the model). Three engine modes in the Generate panel:

- **Samples** — the deterministic sample engine (default).
- **Hybrid** — MusicGen generates a harmonic/melodic bed *conditioned on
  your active reference* (musicgen-melody), and the sample engine
  arranges your drums, loops, and transitions on top, then mixes and
  masters everything. This is usually the best-sounding mode.
- **Neural clip** — pure end-to-end: console prompts become ~24s
  MusicGen clips, reference-conditioned when a reference is active.

Runs locally: ~1-2x realtime on Apple Silicon (MPS), slower on CPU.
Tier 2 (LoRA fine-tuning on your licensed corpus + preference data)
plugs into app/neural.py's `_load()` when you're ready.

## Mixing & mastering

Generated audio is rendered as stems and mixed through a real chain
(app/mixing.py): EQ carving per layer, kick-sidechained bass and synth,
convolution reverb sends, saturation, and a limiter. Songs get section
transitions (snare fills, noise risers, kick drops before big sections)
and bass/synth chord movement in the reference's key. If Matchering is
installed (it's in requirements) and a reference is active, every song
also gets a *_mastered.wav matched to the reference's loudness and EQ —
the Ideas list shows both versions.

## How matching works

Every file — samples and the reference alike — gets a fingerprint
(analysis.py): tempo, estimated key (Krumhansl–Schmuckler on chroma),
spectral shape, MFCC timbre vector, onset rate, and harmonic/percussive
energy split. Ranking (matcher.py) blends cosine timbre similarity,
circle-of-fifths key compatibility (relative major/minor scores ~1.0),
and tempo fit across musical ratios (half-time and double-time count).

## Roadmap

- **Category stem export** — split a generated song into stems grouped
  by category on export: drums (kick+snare+hat), percs/fx, bass
  (optionally frequency-split into sub/mid/high via crossover filters),
  other instruments (synth), atmospheres/textures (neural bed + reverb
  layers), vocals (empty until the app generates vocals). Cheap to add:
  the generator already renders separate stems before mixing them down —
  this just means keeping and grouping them instead of discarding them.
- **Source separation for existing audio** — the above only works for
  audio this app generates. Splitting an already-mixed reference track
  or an outside recording into the same categories needs a trained
  separation model (the classic open option is Demucs, from the same
  family as MusicGen) since a finished mix can't be un-mixed with
  filters alone. Demucs' native drums/bass/vocals/other split would be
  the coarse pass; finer categories (percs/fx apart from drums,
  atmospheres apart from other, sub/mid/high bass) would layer the
  app's own frequency/transient analysis on top.

## Scaling path

The frontend only talks to the API in app/main.py, so the local tool and
a future hosted version share one contract:

- **Native desktop feel**: wrap the same server + page in Tauri or Electron.
- **Web/multi-user**: move SQLite → Postgres + pgvector (store
  `feature_vector()` directly and rank with a vector index), run
  indexing as background workers, put uploads on object storage.
- **Better matching later**: swap the hand-built fingerprint for audio
  embeddings (CLAP, OpenL3) — only `analyze_file` and
  `feature_vector()` change; the API and UI stay identical.
- **Neural structure/arrangement**: `structure.py` is the seam. Today it
  segments via spectrogram self-similarity; later, train a CNN on
  spectrogram patches (plus your dataset.jsonl) to predict section
  labels and generate arrangements. The generator only consumes the
  `sections` list, so nothing downstream changes.
- **Learned classifier**: BUILT — see below. The next neural rung is
  swapping its fingerprint features for spectrogram CNN embeddings.

## Layout

```
app/
  analysis.py   # fingerprint extraction (librosa)
  classifier.py # kick/snare/hat/perc/bass/synth/loop categorization
  indexer.py    # library walk + SQLite store, incremental
  matcher.py    # scoring: timbre / key / tempo blend
  structure.py  # spectrogram self-similarity segmentation (+ PNG render)
  generator.py  # drum loop + song assembly, dataset.jsonl export
  main.py       # FastAPI server + endpoints
  static/index.html  # drag-and-drop UI

Generated audio: ~/.samplematch/generated/
Dataset log:     ~/.samplematch/dataset.jsonl
```
