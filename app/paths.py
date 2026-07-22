"""
Central data directory resolver.

Locally (desktop use), everything lives under ~/.samplematch, same as
always. In a container (Railway, Docker, etc.), set the DATA_DIR
environment variable to a mounted volume path (e.g. /data) so the
library index, generated audio, and models survive redeploys — without
a persistent volume, anything written here is wiped on every deploy.

Every other module imports DATA_ROOT from here instead of hardcoding
Path.home() / ".samplematch", so this is the only place that needs to
know about the environment.
"""

import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("DATA_DIR", str(Path.home() / ".samplematch")))
DATA_ROOT.mkdir(parents=True, exist_ok=True)
