"""
Prompt interpreter.

Turns a free-text prompt like

    "dark 140 bpm halftime, sparse hats, heavy swing, 4 bars"

into generation parameters. Rule-based and fully transparent: the API
returns exactly what was understood, so you can engineer prompts with
a tight feedback loop.

Scaling seam: replace `parse_prompt` with an LLM call returning the
same dict (the docstring below is effectively the system prompt you'd
use). Everything downstream — generator, API, UI — stays identical.

Recognized vocabulary:
  tempo     "140 bpm", "140bpm", "at 95", "halftime"/"half time",
            "doubletime"/"double time", "slow", "fast"
  density   "sparse", "minimal", "stripped", "busy", "dense", "full"
  swing     "swing"/"swung" (+"heavy"/"light"/"slight" modifiers),
            "straight", "quantized"
  length    "N bars", "long"/"short" (songs: minutes, e.g. "2 minutes")
  tone      "dark", "deep", "warm", "moody" vs "bright", "crisp",
            "airy", "sharp"
  energy    "chill", "laid back", "ambient" vs "hard", "aggressive",
            "driving", "intense"
  seed      "seed 12345"
"""

from __future__ import annotations

import re


def parse_prompt(text: str) -> dict:
    """Returns only the keys the prompt actually specified."""
    t = " " + text.lower().strip() + " "
    out: dict = {}
    notes: list[str] = []

    # --- tempo ---
    m = re.search(r"(\d{2,3})\s*bpm", t) or re.search(r"\bat\s+(\d{2,3})\b", t)
    if m:
        bpm = float(m.group(1))
        if 40 <= bpm <= 220:
            out["bpm"] = bpm
            notes.append(f"bpm {int(bpm)}")
    if re.search(r"half[\s-]?time", t):
        out["tempo_scale"] = 0.5
        notes.append("halftime feel")
    elif re.search(r"double[\s-]?time", t):
        out["tempo_scale"] = 2.0
        notes.append("doubletime feel")
    elif "bpm" not in " ".join(notes):
        if re.search(r"\bslow(er)?\b", t):
            out.setdefault("tempo_scale", 0.85)
            notes.append("slower")
        elif re.search(r"\bfast(er)?\b|\buptempo\b", t):
            out.setdefault("tempo_scale", 1.15)
            notes.append("faster")

    # --- density ---
    if re.search(r"sparse|minimal|stripped|skeletal|spac(e|ious)", t):
        out["density"] = 0.25
        notes.append("sparse")
    elif re.search(r"busy|dense|full|layered|maximal", t):
        out["density"] = 0.8
        notes.append("busy")

    # --- swing ---
    if re.search(r"straight|quantized|rigid", t):
        out["swing"] = 0.0
        notes.append("straight")
    elif re.search(r"swing|swung|shuffle|groov", t):
        amt = 0.3
        if re.search(r"heavy|hard|deep|drunk", t):
            amt = 0.5
        elif re.search(r"light|slight|subtle|touch", t):
            amt = 0.15
        out["swing"] = amt
        notes.append(f"swing {amt}")

    # --- bars / length ---
    m = re.search(r"(\d{1,2})\s*bars?\b", t)
    if m:
        bars = int(m.group(1))
        if 1 <= bars <= 8:
            out["bars"] = bars
            notes.append(f"{bars} bars")
    m = re.search(r"(\d{1,2}(?:\.\d)?)\s*min(ute)?s?\b", t)
    if m:
        mins = float(m.group(1))
        if 0.5 <= mins <= 8:
            out["target_seconds"] = mins * 60
            notes.append(f"~{mins:g} min")
    elif re.search(r"\bshort\b", t):
        out["target_seconds"] = 100.0
        notes.append("short")
    elif re.search(r"\blong\b|extended", t):
        out["target_seconds"] = 260.0
        notes.append("long")

    # --- tone bias (sample selection) ---
    dark = bool(re.search(r"dark|deep|warm|moody|murky|dusty|lo-?fi|underground", t))
    bright = bool(re.search(r"bright|crisp|airy|sharp|shiny|clean|glassy", t))
    if dark and not bright:
        out["tone_bias"] = -1.0
        notes.append("dark tone")
    elif bright and not dark:
        out["tone_bias"] = 1.0
        notes.append("bright tone")

    # --- energy (nudges density + arrangement) ---
    if re.search(r"chill|laid[\s-]?back|ambient|mellow|relaxed", t):
        out.setdefault("density", 0.3)
        out["energy"] = "low"
        notes.append("chill energy")
    elif re.search(r"hard|aggressive|driving|intense|banging|heavy(?!\s*swing)", t):
        out.setdefault("density", 0.7)
        out["energy"] = "high"
        notes.append("high energy")

    # --- seed ---
    m = re.search(r"seed\s*[:#]?\s*(\d+)", t)
    if m:
        out["seed"] = int(m.group(1))
        notes.append(f"seed {m.group(1)}")

    out["interpreted"] = notes if notes else ["(nothing recognized — see README vocabulary)"]
    return out


# ---------------------------------------------------------------- intents

def parse_intent(text: str) -> dict:
    """
    Console-level parsing: figures out WHAT to do, not just with which
    parameters. Returns {"action", "weights", "params", "interpreted"}.

    Actions:
      loop   — "make a loop", "drums", "beat", "groove"
      song   — "song", "track", "full idea", "arrangement"
      match  — "match", "rerank", "find samples", plus weight language:
               "focus on timbre", "more tempo", "ignore key"
    """
    t = " " + text.lower() + " "
    params = parse_prompt(text)
    interpreted = [n for n in params.pop("interpreted") if not n.startswith("(nothing")]

    action = None
    if re.search(r"\b(song|track|full|arrangement|idea)s?\b", t):
        action = "song"
    if re.search(r"\b(loop|drum|beat|groove|pattern)s?\b", t) and action is None:
        action = "loop"
    if re.search(r"\b(match|re-?rank|find|search|similar)\b", t):
        action = "match"

    weights = {}
    for word, key in (("timbre", "w_timbre"), ("texture", "w_timbre"),
                      ("key", "w_key"), ("harmony", "w_key"),
                      ("tempo", "w_tempo"), ("bpm", "w_tempo")):
        if re.search(rf"(focus(ing)?( on)?|prioritiz\w*|more|mostly)\s+(\w+\s+)?{word}", t):
            weights[key] = 0.7
            interpreted.append(f"focus {word}")
        if re.search(rf"(ignore|no|without|skip)\s+{word}", t):
            weights[key] = 0.0
            interpreted.append(f"ignore {word}")
    if weights:
        for k in ("w_timbre", "w_key", "w_tempo"):
            weights.setdefault(k, 0.15 if 0.7 in weights.values() else 0.33)
        if action is None:
            action = "match"

    if action is None:
        action = "loop"   # sensible default for a beat tool
        interpreted.append("(no action word found — defaulting to loop)")
    else:
        interpreted.insert(0, f"action: {action}")

    return {"action": action, "weights": weights or None,
            "params": params, "interpreted": interpreted}
