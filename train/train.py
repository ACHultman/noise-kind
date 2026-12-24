"""Train the classifier on the fit split of FSD50K.

    uv run python train/train.py --seed 0
    uv run python train/train.py --seed 0 --licences all --name nc-ablation   # research only, never shipped

Reads the mel cache written by data/extract_features.py. Writes
$NOISE_KIND_RUNS/<name>/seed<k>/{model.pt,log.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from noisekind import frontend as F
from noisekind import metrics as M
from noisekind.augment import Augment, log_normalise
from noisekind.cache import MelCache
from noisekind.datasets import fsd50k
from noisekind.model import NoiseKindNet, count_parameters
from noisekind.paths import FSD_ROOT, RUNS_ROOT
from noisekind.predict import clip_windows, device, pool, window_logits
from noisekind.taxonomy import CATEGORIES, OTHER


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="main")
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--licences", choices=["clean", "all"], default="clean")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--balance", type=float, default=0.5, help="clips are drawn with probability proportional to class_count ** -balance")
    ap.add_argument("--aux", type=float, default=1.0, help="weight of the auxiliary loss on FSD50K's 200 fine labels; 0 turns it off")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = device()
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    clips = fsd50k()
    if args.licences == "clean":
        usable = [c for c in clips if c.fit]
    else:
        usable = [c for c in clips if c.group != "test" and c.label >= 0 and not c.external]
    train = [c for c in usable if c.group == "train"]
    val = [c for c in usable if c.group == "val"]
    cache = MelCache("fsd50k")
    k = len(CATEGORIES)

    offsets = np.array([cache.index[c.key][0] for c in train])
    frames = np.array([cache.index[c.key][1] for c in train])
    labels = np.array([c.label for c in train])
    counts = np.bincount(labels, minlength=k)
    # balance = 0.5 is square-root balancing: rare classes are drawn more often, but not to parity.
    weight = counts[labels] ** -args.balance
    weight = weight / weight.sum()
    print(f"train {len(train)} clips {dict(zip(CATEGORIES, counts.tolist()))}; val {len(val)} clips; device {dev}", flush=True)

    # Auxiliary targets: FSD50K's own 200 labels (with ancestors), multi-hot. The extra head
    # is only a training signal: "hammer", "knock" and "slam" are different targets for it even
    # though two of them are 'other' for the product. It is thrown away at export.
    vocabulary = [r[1] for r in csv.reader((FSD_ROOT / "FSD50K.ground_truth" / "vocabulary.csv").open())]
    fine_of = {r["fname"]: r["labels"].split(",") for r in csv.DictReader((FSD_ROOT / "FSD50K.ground_truth" / "dev.csv").open())}
    fine = np.zeros((len(train), len(vocabulary)), dtype=np.float32)
    for i, c in enumerate(train):
        fine[i, [vocabulary.index(name) for name in fine_of[c.key]]] = 1.0
    other_idx = np.nonzero(labels == OTHER)[0]

    def batch_mel(idx: np.ndarray) -> torch.Tensor:
        start = offsets[idx] + (rng.random(len(idx)) * (frames[idx] - F.FRAMES + 1)).astype(np.int64)
        rows = start[:, None] + np.arange(F.FRAMES)[None, :]
        return torch.from_numpy(cache.data[rows]).to(dev)

    # Input standardisation from un-augmented training windows.
    sample = log_normalise(batch_mel(rng.choice(len(train), 4096, p=weight)))
    mean, std = float(sample.mean()), float(sample.std())

    model = NoiseKindNet(width=args.width).to(dev)
    model.mean.fill_(mean)
    model.std.fill_(std)
    aux_head = nn.Linear(model.embedding, len(vocabulary)).to(dev)
    fine_t = torch.from_numpy(fine).to(dev)
    print(f"{count_parameters(model)} parameters; input mean {mean:.3f} std {std:.3f}", flush=True)

    val_windows, val_owner = clip_windows(cache, val)
    val_y = np.array([c.label for c in val])

    steps_per_epoch = len(train) // args.batch
    total = steps_per_epoch * args.epochs
    warmup = 2 * steps_per_epoch
    opt = torch.optim.AdamW([*model.parameters(), *aux_head.parameters()], lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / (total - warmup)))
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    aux_fn = nn.BCEWithLogitsLoss()
    aug = Augment(dev, gen)

    out = RUNS_ROOT / args.name / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.0
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for _ in range(steps_per_epoch):
            idx = rng.choice(len(train), args.batch, p=weight)
            m = batch_mel(idx)
            y = torch.from_numpy(labels[idx]).to(dev)
            fine_y = fine_t[torch.from_numpy(idx).to(dev)]
            if args.no_augment:
                x = log_normalise(m)
            else:
                bg = rng.choice(other_idx, args.batch)
                m, mixed = aug.mel(m, batch_mel(bg))
                # The fine labels of an audible background are present in the mix.
                fine_y = torch.maximum(fine_y, fine_t[torch.from_numpy(bg).to(dev)] * mixed.view(-1, 1).float())
                x = aug.mask(log_normalise(m))
            z = model.features(x.unsqueeze(1))
            loss = loss_fn(model.head(z), y)
            if args.aux > 0:
                loss = loss + args.aux * len(vocabulary) / 8 * aux_fn(aux_head(z), fine_y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()
        model.eval()
        p = pool(window_logits(model, val_windows), val_owner, len(val))
        c = M.confusion(val_y, p.argmax(1), k)
        row = {"epoch": epoch + 1, "loss": running / steps_per_epoch, "val_macro_f1": M.macro_f1(c), "val_accuracy": M.accuracy(c),
               "val_balanced_accuracy": M.balanced_accuracy(c)}
        history.append(row)
        best = max(best, row["val_macro_f1"])
        print(f"epoch {epoch + 1:3d} loss {row['loss']:.4f} val macro-F1 {row['val_macro_f1']:.4f} acc {row['val_accuracy']:.4f} bal-acc {row['val_balanced_accuracy']:.4f} ({time.time() - t0:.0f} s)", flush=True)

    # The last epoch is the model. No checkpoint is picked by validation score: the validation
    # set has 10 to 43 clips of the rare classes, and choosing an epoch on that is choosing on noise.
    state = {name: t.detach().cpu() for name, t in model.state_dict().items()}
    torch.save({"state": state, "width": args.width, "seed": args.seed, "epoch": args.epochs, "licences": args.licences}, out / "model.pt")
    (out / "log.json").write_text(
        json.dumps({"args": vars(args), "train_clips": len(train), "val_clips": len(val), "class_counts": dict(zip(CATEGORIES, counts.tolist())),
                    "parameters": count_parameters(model), "seconds": time.time() - t0, "final_val_macro_f1": history[-1]["val_macro_f1"], "best_val_macro_f1_seen": best, "history": history,
                    "torch": torch.__version__, "device": str(dev)}, indent=2)
    )


if __name__ == "__main__":
    main()
