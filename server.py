"""
Cloud entrypoint (Railway / Docker / any container host).

Differs from launcher.py (the desktop version) in three ways:
  - binds 0.0.0.0 instead of 127.0.0.1 (must be reachable from outside
    the container)
  - reads the PORT env var (Railway assigns this dynamically; falls
    back to 8756 for local `docker run` testing)
  - never opens a browser — there's no local display to open one on

Run directly:  python server.py
Or via uvicorn: uvicorn app.main:app --host 0.0.0.0 --port $PORT
"""

import os

import uvicorn

from app.main import app

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8756))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
