"""
Library indexer.

Walks a sample library folder, fingerprints every audio file, and stores
results in SQLite. Incremental: files are skipped if unchanged (mtime+size),
so re-indexing a big library after adding a few packs is fast.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from .paths import DATA_ROOT

from .analysis import analyze_file, Fingerprint
from .classifier import classify

AUDIO_EXTS = {".wav", ".aiff", ".aif", ".flac", ".mp3", ".ogg", ".m4a"}

DB_PATH = DATA_ROOT / "library.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    filename TEXT NOT NULL,
    folder TEXT NOT NULL,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    fingerprint TEXT NOT NULL,      -- Fingerprint JSON
    category TEXT,
    role TEXT,
    bars REAL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_samples_folder ON samples(folder);
CREATE INDEX IF NOT EXISTS idx_samples_category ON samples(category);
"""


class IndexStatus:
    """Shared progress object so the UI can poll while indexing runs."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.total = 0
        self.done = 0
        self.errors = 0
        self.current = ""

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "running": self.running,
                "total": self.total,
                "done": self.done,
                "errors": self.errors,
                "current": self.current,
            }


status = IndexStatus()


def get_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(_SCHEMA)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(samples)")}
    for col, typ in (("category", "TEXT"), ("role", "TEXT"), ("bars", "REAL")):
        if col not in cols:
            conn.execute(f"ALTER TABLE samples ADD COLUMN {col} {typ}")
    conn.row_factory = sqlite3.Row
    return conn


def scan_audio_files(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )


def index_library(root: str | Path) -> None:
    """Fingerprint every audio file under root. Safe to re-run (incremental)."""
    root = Path(root).expanduser().resolve()
    files = scan_audio_files(root)

    with status.lock:
        status.running = True
        status.total = len(files)
        status.done = 0
        status.errors = 0

    conn = get_db()
    try:
        for f in files:
            with status.lock:
                status.current = f.name
            try:
                st = f.stat()
                row = conn.execute(
                    "SELECT mtime, size FROM samples WHERE path = ?", (str(f),)
                ).fetchone()
                if row and row["mtime"] == st.st_mtime and row["size"] == st.st_size:
                    continue  # unchanged, skip

                fp = analyze_file(f)
                cls = classify(fp, str(f))
                # learned model overrides heuristic fallback (keyword labels stay)
                if cls["role"] != "song":
                    from .classifier import _keyword_category
                    if _keyword_category(str(f)) is None:
                        try:
                            from . import ml_classifier
                            pred = ml_classifier.predict_category(fp)
                            if pred and not (cls["role"] == "loop"
                                             and pred in ("kick", "snare", "hat", "perc")):
                                cls["category"] = pred
                        except Exception:
                            pass
                conn.execute(
                    """INSERT INTO samples (path, filename, folder, mtime, size, fingerprint,
                                            category, role, bars, error)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                       ON CONFLICT(path) DO UPDATE SET
                         mtime=excluded.mtime, size=excluded.size,
                         fingerprint=excluded.fingerprint,
                         category=excluded.category, role=excluded.role,
                         bars=excluded.bars, error=NULL""",
                    (str(f), f.name, str(f.parent), st.st_mtime, st.st_size, fp.to_json(),
                     cls["category"], cls["role"], cls["bars"]),
                )
                conn.commit()
            except Exception as e:  # keep indexing past bad files
                with status.lock:
                    status.errors += 1
                conn.execute(
                    """INSERT INTO samples (path, filename, folder, mtime, size, fingerprint, error)
                       VALUES (?, ?, ?, 0, 0, '{}', ?)
                       ON CONFLICT(path) DO UPDATE SET error=excluded.error""",
                    (str(f), f.name, str(f.parent), str(e)),
                )
                conn.commit()
            finally:
                with status.lock:
                    status.done += 1
    finally:
        conn.close()
        with status.lock:
            status.running = False
            status.current = ""


def load_all_samples() -> list[dict]:
    """All successfully indexed samples with parsed fingerprints."""
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT id, path, filename, folder, fingerprint, category, role, bars"
            " FROM samples WHERE error IS NULL"
        ).fetchall()
    finally:
        conn.close()
    out = []
    for r in rows:
        try:
            fp = Fingerprint.from_json(r["fingerprint"])
        except Exception:
            continue
        out.append({
            "id": r["id"], "path": r["path"], "filename": r["filename"],
            "folder": r["folder"], "fp": fp,
            "category": r["category"], "role": r["role"], "bars": r["bars"],
        })
    return out


def library_stats() -> dict:
    conn = get_db()
    try:
        total = conn.execute("SELECT COUNT(*) FROM samples WHERE error IS NULL").fetchone()[0]
        errs = conn.execute("SELECT COUNT(*) FROM samples WHERE error IS NOT NULL").fetchone()[0]
    finally:
        conn.close()
    return {"indexed": total, "errors": errs}


def category_stats() -> dict:
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT category, role, COUNT(*) c FROM samples"
            " WHERE error IS NULL GROUP BY category, role"
        ).fetchall()
    finally:
        conn.close()
    out: dict = {}
    for r in rows:
        out.setdefault(r["category"] or "unknown", {})[r["role"] or "?"] = r["c"]
    return out
