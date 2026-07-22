"""
Desktop launcher for The Freq.

Starts the local server and opens the UI in the default browser.
Bundled builds have no console, so all crashes are written to
~/Library/Logs/TheFreq.log (macOS) or ~/.samplematch/app.log.
(App data stays under ~/.samplematch for continuity with earlier
installs of this app, formerly named SampleMatch.)
"""
import sys
import platform
import threading
import time
import traceback
import webbrowser
from pathlib import Path

PORT = 8756

if platform.system() == "Darwin":
    LOG = Path.home() / "Library" / "Logs" / "TheFreq.log"
else:
    LOG = Path.home() / ".samplematch" / "app.log"
LOG.parent.mkdir(parents=True, exist_ok=True)


def log(msg: str):
    with open(LOG, "a") as f:
        f.write(msg + "\n")


def _open_browser():
    time.sleep(1.2)
    webbrowser.open(f"http://127.0.0.1:{PORT}")


if __name__ == "__main__":
    try:
        log("--- launch ---")
        import uvicorn
        from app.main import app  # heavy imports (librosa) happen here
        log("imports ok")

        threading.Thread(target=_open_browser, daemon=True).start()
        uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
    except OSError as e:
        if "address already in use" in str(e).lower():
            log("port in use — opening existing instance")
            webbrowser.open(f"http://127.0.0.1:{PORT}")
        else:
            log(traceback.format_exc())
            sys.exit(1)
    except Exception:
        log(traceback.format_exc())
        sys.exit(1)
