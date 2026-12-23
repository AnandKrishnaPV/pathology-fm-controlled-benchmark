"""Twenty further runs of QViT and its two classical twins, and a test of whether the trained heads need their four maps.

The settings are those of qvit_experiments.py: AdamW with weight decay 1e-4, a one-cycle schedule, 20 epochs, batches of
128 tiles, peak learning rate 1e-2 for the four maps and 2e-3 for all other parameters. Here the seed also fixes the
initial weights (see qvit_batched.Heads), and the heads of all seeds are trained side by side.
After training, every head is tested on CRC-VAL-HE-7K as trained and with the outputs of some of its maps set to zero:
all four (QKVF), query and key (QK), or feed-forward (F).

Usage: python code/qvit_repeat_runs.py <tokdir> [number of seeds, default 20]      (tokdir: see tokens.py)
Writes results/qvit_repeat_runs.csv and results/qvit_repeat_preds.npz (predicted labels, seeds x tiles).
"""
import math
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import labels_from_paths, metrics
from qvit_batched import Heads, Sim, layer_norm_tokens

KINDS, OFF = ("quantum", "matched", "same"), ("QKVF", "QK", "F")


def schedule(steps):
    """Learning-rate factor and beta1 of torch's OneCycleLR at every step."""
    o = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    s = torch.optim.lr_scheduler.OneCycleLR(o, max_lr=1.0, total_steps=steps, pct_start=0.1)
    out = []
    for _ in range(steps):
        out.append((o.param_groups[0]["lr"], o.param_groups[0]["betas"][0])); o.step(); s.step()
    return out


def train(kind, X, y, seeds, q=8, L=2, epochs=20, bs=128, min_steps=400):
    """X: layer-normalized tokens (n, T, d) on the device; y: labels. Returns the trained heads and their final training loss."""
    dev, (n, _, d), M = X.device, X.shape, len(seeds)
    y = torch.as_tensor(y, device=dev)
    H = Heads(kind, d, seeds, q=q, L=L, sim=Sim(q, dev)).to(dev)
    core = H.core_params()
    rest = [p for p in H.parameters() if not any(p is c for c in core)]
    groups = [(core, 1e-2), (rest, 2e-3)]                                                        # parameters, peak learning rate
    opt = torch.optim.AdamW([dict(params=p) for p, _ in groups], lr=1e-3, weight_decay=1e-4, fused=dev.type == "cuda")
    steps = max(min_steps, epochs * math.ceil(n / bs))
    plan, gens = schedule(steps), [torch.Generator().manual_seed(s) for s in seeds]
    step, tail = 0, []
    while step < steps:
        order = torch.stack([torch.randperm(n, generator=g) for g in gens]).to(dev)              # one tile order per seed
        for b in range(0, n, bs):
            if step >= steps:
                break
            idx = order[:, b:b + bs]
            loss = -(F.one_hot(y[idx], 9).float() * F.log_softmax(H(X[idx]), -1)).sum(-1).mean(1)    # one loss per head
            opt.zero_grad(); loss.sum().backward()
            f, beta = plan[step]
            for (_, peak), g in zip(groups, opt.param_groups):
                g["lr"], g["betas"] = peak * f, (beta, 0.999)
            opt.step(); step += 1
            if step > steps - 100:
                tail.append(loss.detach())
    return H, torch.stack(tail).mean(0).cpu().numpy()


@torch.no_grad()
def predict(H, X, bs=512, off=""):
    """Class probabilities of every head, (M, n, 9); off: letters of the maps whose outputs are set to zero."""
    H.off = off
    p = torch.cat([torch.softmax(H(X[i:i + bs][None].expand(H.M, -1, -1, -1)), -1) for i in range(0, len(X), bs)], 1).cpu().numpy()
    H.off = ""
    return p


def bacc(y, pred):
    """Balanced accuracy: mean recall over the nine classes."""
    return float(np.mean([(pred[y == c] == c).mean() for c in range(9)]))


if __name__ == "__main__":
    tok, seeds = sys.argv[1], list(range(int(sys.argv[2]) if len(sys.argv) > 2 else 20))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ytr, yte = (labels_from_paths([l.strip() for l in open(f"features/{s}_paths.txt")]) for s in ("nct", "val"))
    rows, preds = [], {}
    for bb in ("phikon", "midnight"):
        Xtr, Xte = (layer_norm_tokens(torch.from_numpy(np.load(f"{tok}/tok_{s}_{bb}.npy")).to(dev)) for s in ("nct", "val"))
        for kind in KINDS:
            H, loss = train(kind, Xtr, ytr, seeds)
            P = predict(H, Xte)
            preds[f"{bb}__{kind}"] = L0 = P.argmax(2).astype(np.uint8)
            for o in OFF:
                preds[f"{bb}__{kind}__off_{o}"] = predict(H, Xte, off=o).argmax(2).astype(np.uint8)
            for m, s in enumerate(seeds):
                p = P[m].astype(np.float64)
                r = dict(backbone=bb, model=kind, seed=s, train_loss=float(loss[m]), bacc=bacc(yte, L0[m]),
                         auc=metrics(yte, p / p.sum(1, keepdims=True), 9)["auc"])
                for o in OFF:
                    l = preds[f"{bb}__{kind}__off_{o}"][m]
                    r[f"bacc_off_{o}"], r[f"labels_changed_off_{o}"] = bacc(yte, l), int((l != L0[m]).sum())
                rows.append(r)
            print(bb, kind, pd.DataFrame(rows[-len(seeds):]).filter(like="bacc").mean().round(4).to_dict(), flush=True)
            pd.DataFrame(rows).to_csv("results/qvit_repeat_runs.csv", index=False)
    np.savez_compressed("results/qvit_repeat_preds.npz", y=yte.astype(np.uint8), **preds)
