"""
Neural backend — Tier 1: pretrained MusicGen, running locally.

Two models, chosen automatically:

  facebook/musicgen-melody  — used when a reference is active: the
                              reference audio conditions the generation
                              (melody/harmony guidance), text refines it
  facebook/musicgen-small   — text-only fallback (smaller download)

Heavy optional dependency (torch + transformers, ~3 GB with weights,
downloaded on first use to ~/.cache/huggingface). Everything degrades
gracefully when it's not installed: `available()` reports status and
the UI greys out neural mode.

Honest expectations: generation runs ~1-2x realtime on Apple Silicon
(MPS) and slower on CPU; clip ceiling is ~30s per pass, so song-length
neural output is produced as a bed and arranged by the sample engine
(hybrid mode) rather than one continuous generation.

Tier 2 seam: fine-tuning (LoRA) would load adapter weights right here —
`_load()` is the only function that changes.
"""

from __future__ import annotations

import time
from pathlib import Path

from .paths import DATA_ROOT

import numpy as np

MUSICGEN_SR = 32000
MAX_SECONDS = 30.0
TOKENS_PER_SECOND = 50

_state: dict = {"model": None, "processor": None, "model_id": None, "device": None,
                "adapter": None}

ADAPTER_DIR = DATA_ROOT / "models" / "lora_adapter"


def available() -> dict:
    try:
        import torch  # noqa
        import transformers  # noqa
    except ImportError as e:
        return {"available": False,
                "reason": f"Neural backend not installed ({e.name}). "
                          "Run: pip install -r requirements-neural.txt"}
    dev = _pick_device()
    has_adapter = ADAPTER_DIR.is_dir() and any(ADAPTER_DIR.iterdir())
    info_path = ADAPTER_DIR / "training_info.json"
    adapter_info = None
    if has_adapter and info_path.is_file():
        try:
            import json
            adapter_info = json.loads(info_path.read_text())
        except Exception:
            pass
    return {"available": True, "device": dev,
            "loaded": _state["model_id"],
            "has_lora_adapter": has_adapter,
            "adapter_info": adapter_info,
            "note": "First generation downloads model weights (1.5-2.5 GB)."}


def _pick_device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load(model_id: str):
    """Lazy-load and cache one model at a time (they're big).
    If a LoRA adapter trained via train/train_lora.py is present at
    ADAPTER_DIR and matches this base model, it's applied automatically —
    this is the entire Stage-0-to-app handoff."""
    adapter_present = ADAPTER_DIR.is_dir() and any(ADAPTER_DIR.iterdir())
    cache_key = f"{model_id}+lora" if adapter_present else model_id
    if _state["model_id"] == cache_key:
        return _state["model"], _state["processor"]

    import torch
    from transformers import AutoProcessor
    device = _pick_device()
    if "melody" in model_id:
        from transformers import MusicgenMelodyForConditionalGeneration as Cls
    else:
        from transformers import MusicgenForConditionalGeneration as Cls
    processor = AutoProcessor.from_pretrained(model_id)
    model = Cls.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
    ).to(device)

    if adapter_present:
        try:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(ADAPTER_DIR))
            model = model.merge_and_unload()  # bake LoRA in for fast inference
        except Exception as e:
            print(f"[neural] Adapter present but failed to load ({e}); "
                  f"falling back to base model.")

    model.eval()
    _state.update({"model": model, "processor": processor,
                   "model_id": cache_key, "device": device,
                   "adapter": adapter_present})
    return model, processor


def generate(prompt: str, seconds: float = 20.0,
             reference_audio: str | None = None,
             seed: int | None = None) -> tuple[np.ndarray, int, dict]:
    """Generate audio. Returns (mono float32 at MUSICGEN_SR, sr, info)."""
    import torch
    import librosa

    seconds = float(min(max(seconds, 4.0), MAX_SECONDS))
    use_melody = bool(reference_audio and Path(reference_audio).is_file())
    model_id = "facebook/musicgen-melody" if use_melody else "facebook/musicgen-small"
    model, processor = _load(model_id)

    kwargs = {"text": [prompt], "padding": True, "return_tensors": "pt"}
    if use_melody:
        # condition on up to 20s of the reference, from 25% in (past the intro)
        ry, _ = librosa.load(reference_audio, sr=MUSICGEN_SR, mono=True)
        start = int(len(ry) * 0.25)
        ry = ry[start: start + MUSICGEN_SR * 20]
        kwargs["audio"] = ry
        kwargs["sampling_rate"] = MUSICGEN_SR

    inputs = processor(**kwargs).to(_state["device"])
    if seed is not None:
        torch.manual_seed(seed)

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=True,
            guidance_scale=3.0,
            max_new_tokens=int(seconds * TOKENS_PER_SECOND),
        )
    audio = out[0].float().cpu().numpy()
    audio = audio.reshape(-1)  # mono
    peak = np.max(np.abs(audio)) or 1.0
    audio = (audio / peak * 0.9).astype(np.float32)

    info = {"model": model_id, "device": _state["device"],
            "conditioned_on_reference": use_melody,
            "generation_time_sec": round(time.time() - t0, 1)}
    return audio, MUSICGEN_SR, info
