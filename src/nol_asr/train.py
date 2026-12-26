"""Train one model and resume safely after an interruption.

    python -m nol_asr.train RUN_DIR --train STORE... --dev STORE... --steps N --seed S
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import FeatureStore
from .model import BLANK, Recognizer, collapse, encode
from .scoring import cer

FRAMES_PER_BATCH = 19200
# The GPU spends time preparing for every new tensor shape, so batches use few lengths.
LENGTH_STEP = 200
# A stuck model repeats a few frequent letters (70-75% CER) or writes almost nothing (98%).
STUCK_STEP, STUCK_CER = 3000, 65


class Stuck(SystemExit):
    """Ends the process with code 3, which tells the launcher not to retry."""

    def __init__(self, message):
        print(message, flush=True)
        super().__init__(3)


def padded(frames):
    return -(-frames // LENGTH_STEP) * LENGTH_STEP


def batches(lengths, frames, seed, epoch):
    """Batches of similar length. The same seed and epoch always give the same order."""
    rng = np.random.default_rng([seed, epoch])
    order = np.argsort(np.asarray(lengths) * rng.uniform(0.9, 1.1, len(lengths)))
    groups, group, longest = [], [], 0
    for i in order:
        longest = max(longest, padded(lengths[i]))
        if group and longest * (len(group) + 1) > frames:
            groups.append(group)
            group, longest = [], padded(lengths[i])
        group.append(int(i))
    groups.append(group)
    return [groups[i] for i in rng.permutation(len(groups))]


def mask_spectrogram(x, rng):
    """SpecAugment: two frequency bands and about one time gap per 1.5 s."""
    for _ in range(2):
        width = rng.integers(0, 28)
        start = rng.integers(0, 80 - width)
        x[:, start : start + width] = 0
    for _ in range(len(x) // 150):
        width = rng.integers(0, 26)
        start = rng.integers(0, len(x) - width)
        x[start : start + width] = 0
    return x


def collate(rows):
    features = torch.zeros(len(rows), padded(max(len(x) for x, _ in rows)), 80)
    for i, (x, _) in enumerate(rows):
        features[i, : len(x)] = torch.from_numpy(x.astype(np.float32))
    targets = [encode(p) for _, p in rows]
    return (
        features,
        torch.tensor([len(x) for x, _ in rows]),
        torch.tensor([i for t in targets for i in t]),
        torch.tensor([len(t) for t in targets]),
    )


@torch.no_grad()
def transcribe(model, store, device):
    """Greedy transcripts in store order."""
    model.eval()
    lengths, out = [i["frames"] for i in store.items], [""] * len(store)
    for group in batches(lengths, FRAMES_PER_BATCH, 0, 0):
        x, n, _, _ = collate([store[i] for i in group])
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            p, n = model(x.to(device), n.to(device))
        for i, frames, k in zip(group, p.argmax(-1).cpu().tolist(), n.tolist()):
            out[i] = collapse(frames[:k])
    model.train()
    return out


def rate(step, steps, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def train(run, train_stores, dev_stores, steps, seed, peak=2e-4, warmup=2000, check=2000, stop_at=None,
          clean=0, middle=0.0, model_size=None, device=None):
    """`clean`: steps before augmentation starts. `middle`: weight of the loss on the middle block."""
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    settings = dict(train=list(map(str, train_stores)), dev=list(map(str, dev_stores)), steps=steps, seed=seed,
                    peak=peak, warmup=warmup, frames=FRAMES_PER_BATCH, clean=clean, middle=middle, model=model_size or {})
    saved = run / "settings.json"
    if saved.exists() and json.loads(saved.read_text()) != settings:
        raise SystemExit(f"{run} was started with other settings")
    saved.write_text(json.dumps(settings, indent=1))
    if (run / "stuck").exists():
        raise Stuck((run / "stuck").read_text())

    stores = [FeatureStore(s) for s in train_stores]
    rows = [(s, i) for s in stores for i in range(len(s))]
    lengths = [s.items[i]["frames"] for s, i in rows]
    dev = {Path(d).name: FeatureStore(d) for d in dev_stores}

    torch.manual_seed(seed)
    model = Recognizer(**(model_size or {})).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), peak, betas=(0.9, 0.98), weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    step, epoch, position = 0, 0, 0
    checkpoint = run / "checkpoint.pt"
    if checkpoint.exists():
        c = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(c["model"])
        optimizer.load_state_dict(c["optimizer"])
        scaler.load_state_dict(c["scaler"])
        step, epoch, position = c["step"], c["epoch"], c["position"]

    records = run / "log.jsonl"
    scored = {r["step"] for r in map(json.loads, records.open()) if "dev_cer" in r} if records.exists() else set()
    log = open(records, "a", buffering=1)

    def check_dev():
        scores = {name: round(float(cer([i["phones"] for i in d.items], transcribe(model, d, device))), 2)
                  for name, d in dev.items()}
        log.write(json.dumps(dict(step=step, dev_cer=scores)) + "\n")
        if step >= STUCK_STEP and np.mean(list(scores.values())) > STUCK_CER:
            (run / "stuck").write_text(f"{run} is stuck at step {step}: {scores}")
            raise Stuck((run / "stuck").read_text())

    if step and step not in scored:  # A crash after the checkpoint lost its dev score and the stuck check.
        check_dev()
    order = batches(lengths, FRAMES_PER_BATCH, seed, epoch)
    started, heard, losses, skipped = time.time(), 0, [], 0
    model.train()
    while step < min(steps, stop_at or steps):
        if position == len(order):
            epoch, position = epoch + 1, 0
            order = batches(lengths, FRAMES_PER_BATCH, seed, epoch)
        # Randomness depends only on seed and step, so a resumed run repeats the original.
        rng = np.random.default_rng([seed, 1, step])
        torch.manual_seed(seed * 1_000_003 + step)
        picked = [rows[i][0][rows[i][1]] for i in order[position]]
        x, n, y, m = collate([(mask_spectrogram(f, rng) if step >= clean else f, p) for f, p in picked])
        for g in optimizer.param_groups:
            g["lr"] = rate(step, steps, peak, warmup)
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            p, k, *early = model(x.to(device), n.to(device), middle > 0)
        ctc = lambda q: nn.functional.ctc_loss(q.transpose(0, 1), y, k.cpu(), m, blank=BLANK, zero_infinity=True)
        loss = (1 - middle) * ctc(p) + middle * ctc(early[0]) if early else ctc(p)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        skipped += not torch.isfinite(norm).item()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
        heard += int(n.sum()) / 100
        step, position = step + 1, position + 1
        if step % 100 == 0:
            log.write(json.dumps(dict(step=step, epoch=epoch, loss=round(float(np.mean(losses)), 4), skipped=skipped,
                                      speed=round(heard / (time.time() - started)))) + "\n")
            losses, heard, started = [], 0, time.time()
        if step % check == 0 or step == steps or step == stop_at:
            state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                         step=step, epoch=epoch, position=position)
            torch.save(state, checkpoint.with_suffix(".tmp"))
            os.replace(checkpoint.with_suffix(".tmp"), checkpoint)
            check_dev()
            started = time.time()
    log.close()
    return model


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("run")
    a.add_argument("--train", nargs="+", required=True)
    a.add_argument("--dev", nargs="+", required=True)
    a.add_argument("--steps", type=int, required=True)
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--peak", type=float, default=2e-4)
    a.add_argument("--warmup", type=int, default=2000)
    a.add_argument("--check", type=int, default=2000)
    a.add_argument("--stop-at", type=int)
    v = a.parse_args()
    train(v.run, v.train, v.dev, v.steps, v.seed, v.peak, v.warmup, v.check, v.stop_at)
