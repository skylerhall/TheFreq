# Stage 0: LoRA fine-tuning MusicGen on your library

This trains an adapter that makes MusicGen generate in the sonic
character of your own library — better/on-brand hybrid-mode beds, not
full song composition (see the app for why that ceiling exists).

## 1. Export your dataset (in the app, on your Mac)

Sidebar → **Neural training** → **Export dataset**. This copies your
indexed samples + generated songs into `~/.samplematch/export/` with
captions, and logs every reference's section structure separately for
future Stage-1 work. Aim for a few hundred clips minimum; more is
better. Check `manifest.json` for the licensed vs. own-material count.

## 2. Get a GPU

You mentioned buying hardware — a single 24GB-VRAM consumer GPU
(RTX 4090 class) is enough for this. Until it arrives, or if you'd
rather not wait, rent one by the hour:

- RunPod (runpod.io) — simplest, pay-by-the-minute, ~$0.30-0.50/hr for
  a 4090 or 3090
- Lambda Labs (lambdalabs.com) — similar pricing, sometimes A100s available
- Vast.ai — cheapest, more variable reliability

A LoRA run on a few hundred clips typically finishes in 1-4 hours —
usually a few dollars total on rented hardware.

## 3. Move the data + script to the GPU box

```bash
# from your Mac
scp -r ~/.samplematch/export user@gpu-box:~/export
scp -r train user@gpu-box:~/train
```

## 4. On the GPU box

```bash
cd ~/train
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-train.txt

python train_lora.py \
  --data ~/export \
  --out ~/adapter \
  --base facebook/musicgen-small \
  --epochs 8 \
  --batch-size 4
```

Watch the loss print every 10 steps — it should trend down. If it's
flat or NaN, stop and lower `--lr` (try 5e-5). Training saves a
checkpoint every 2 epochs into `~/adapter/epochN/`, plus a final one.

## 5. Bring the adapter home

```bash
# from your Mac
scp -r user@gpu-box:~/adapter/final ~/.samplematch/models/lora_adapter
```

Re-open the app — the neural status panel will show the adapter is
loaded, and Hybrid/Neural modes will use it automatically.

## Notes

- `--base facebook/musicgen-melody` trains the reference-conditioned
  model instead — do this if hybrid mode (reference-steered beds) is
  your main use case. It's a larger model; expect a longer run.
- Only personal/licensed material should go into an export you intend
  to keep — check captions.jsonl's "license" field per clip.
- This produces a style-adapted *short-clip* generator. It does not
  compose multi-section songs; that's what the sample engine's
  arrangement logic (structure.py + generator.py) still handles.
