"""
train_lora.py — LoRA fine-tuning for MusicGen (Stage 0).

RUNS ON A CUDA GPU, NOT ON YOUR MAC. See train/README.md for the full
workflow: export a dataset in the app, copy this `train/` folder plus
the export to a GPU box (rented — RunPod/Lambda/Vast — or your own
incoming hardware), run this script there, then copy the resulting
adapter folder back into the app.

What this does:
  1. Loads facebook/musicgen-small (or -melody) in fp16
  2. Wraps its decoder in a LoRA adapter (peft) — only ~1-2% of
     parameters train, so a single consumer 24GB GPU is enough
  3. Trains on your exported (audio, caption) pairs from captions.jsonl
  4. Saves the adapter (tens of MB, not the whole model) to --out

Usage:
    python train_lora.py --data /path/to/export --out ./adapter \\
        --base facebook/musicgen-small --epochs 8 --batch-size 4

Requires (on the GPU box): torch, transformers, peft, accelerate,
torchaudio, soundfile. Not in the Mac app's requirements — this script
lives in its own directory precisely so the Mac app's dependency list
stays clean.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader


class CaptionedAudioDataset(Dataset):
    """Reads captions.jsonl + audio/ from an app export folder."""

    def __init__(self, export_dir: Path, processor, sample_rate: int = 32000,
                clip_seconds: float = 20.0):
        self.root = export_dir
        self.processor = processor
        self.sr = sample_rate
        self.clip_len = int(sample_rate * clip_seconds)
        self.rows = []
        with open(export_dir / "captions.jsonl") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (export_dir / e["file"]).is_file():
                    self.rows.append(e)
        if not self.rows:
            raise ValueError(f"No usable clips found in {export_dir}/captions.jsonl")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        path = self.root / row["file"]
        wav, sr = torchaudio.load(str(path))
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != self.sr:
            wav = torchaudio.functional.resample(wav, sr, self.sr)
        wav = wav.squeeze(0)
        if len(wav) > self.clip_len:
            start = torch.randint(0, len(wav) - self.clip_len, (1,)).item()
            wav = wav[start: start + self.clip_len]
        else:
            wav = torch.nn.functional.pad(wav, (0, self.clip_len - len(wav)))
        return {"audio": wav, "text": row["text"]}


def collate(batch, processor, device):
    texts = [b["text"] for b in batch]
    audios = [b["audio"].numpy() for b in batch]
    inputs = processor(
        text=texts, audio=audios, sampling_rate=32000,
        padding=True, return_tensors="pt",
    )
    return {k: v.to(device) for k, v in inputs.items()}


def build_lora_model(base_model: str, device: str):
    from transformers import MusicgenForConditionalGeneration, AutoProcessor
    from peft import LoraConfig, get_peft_model

    processor = AutoProcessor.from_pretrained(base_model)
    model = MusicgenForConditionalGeneration.from_pretrained(
        base_model, torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)

    # Target the decoder's attention projections — where style/timbre
    # adaptation lives; leaving the text encoder and audio codec frozen
    # keeps training stable and the adapter small.
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["k_proj", "v_proj", "q_proj", "out_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model, processor


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no CUDA GPU found. LoRA training on CPU is impractically "
              "slow (this is expected to run on a rented/owned GPU — see README).")

    model, processor = build_lora_model(args.base, device)
    ds = CaptionedAudioDataset(Path(args.data), processor, clip_seconds=args.clip_seconds)
    print(f"Loaded {len(ds)} captioned clips from {args.data}")

    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda b: collate(b, processor, device),
        num_workers=2, drop_last=True,
    )
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr)

    model.train()
    step = 0
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        for batch in loader:
            optim.zero_grad()
            out = model(**batch, labels=batch["input_ids"])
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            optim.step()
            epoch_loss += loss.item()
            step += 1
            if step % 10 == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f}")
        print(f"=== epoch {epoch} avg loss {epoch_loss / max(len(loader), 1):.4f} ===")

        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            out_dir = Path(args.out) / f"epoch{epoch+1}"
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(out_dir))
            print(f"Saved adapter -> {out_dir}")

    final = Path(args.out) / "final"
    final.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final))
    with open(final / "training_info.json", "w") as f:
        json.dump({"base_model": args.base, "clips": len(ds),
                   "epochs": args.epochs, "batch_size": args.batch_size,
                   "lr": args.lr}, f, indent=2)
    print(f"Done. Final adapter -> {final}")
    print("Copy this folder back to your Mac into "
          "~/.samplematch/models/lora_adapter/ to use it in the app.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="Path to app export folder "
                    "(contains captions.jsonl + audio/)")
    ap.add_argument("--out", default="./adapter", help="Where to save the adapter")
    ap.add_argument("--base", default="facebook/musicgen-small",
                    help="Base model: facebook/musicgen-small or -melody")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip-seconds", type=float, default=20.0)
    ap.add_argument("--save-every", type=int, default=2)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
