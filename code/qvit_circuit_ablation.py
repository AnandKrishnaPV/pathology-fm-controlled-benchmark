"""How much does the trained QViT depend on its circuits? Inference only (CRC-VAL-HE-7K, Phikon tokens, seed 0).

The saved QViT (results/qvit8_phikon_seed0.pt) is evaluated with the outputs of some or all circuits set to zero.
Everything else (front end, residual connections, classifier) stays as trained. Differences in balanced accuracy are
given with 95% intervals from 1,000 paired bootstrap resamples of the test tiles.

Usage: python code/qvit_circuit_ablation.py <tokdir>      (tokdir holds tok_val_phikon.npy, see tokens.py)
Writes results/qvit_circuit_ablation.csv
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import labels_from_paths
from qvit import EncoderHead

y = labels_from_paths([l.strip() for l in open("features/val_paths.txt")])
X = torch.from_numpy(np.load(f"{sys.argv[1]}/tok_val_phikon.npy").astype(np.float32))
model = EncoderHead(X.shape[-1], 8, 2, "quantum")
r = model.load_state_dict(torch.load("results/qvit8_phikon_seed0.pt", map_location="cpu", weights_only=True), strict=False)
assert not r.unexpected_keys and all(k.endswith("czsign") for k in r.missing_keys), r   # constant buffer added to the code later
model.eval()


class Zero(torch.nn.Module):
    def forward(self, z, shots=None):
        return torch.zeros_like(z)


@torch.no_grad()
def labels(off=""):
    keep = {n: getattr(model, n) for n in off}
    for n in off:
        setattr(model, n, Zero())
    p = np.concatenate([model(X[i:i + 256]).argmax(1).numpy() for i in range(0, len(X), 256)])
    for n, m in keep.items():
        setattr(model, n, m)
    return p


rng = np.random.default_rng(0)
W = np.stack([np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)) for _ in range(1000)])
C = [y == c for c in range(9)]


def bacc(p, w=None):
    ok = p == y
    if w is None:
        return np.mean([ok[c].mean() for c in C])
    return np.mean([w[:, c & ok].sum(1) / w[:, c].sum(1) for c in C], 0)


full = labels()
saved = np.load("results/qvit_test_probs.npz")["phikon__quantum"].argmax(1)
print("labels equal to the saved run:", int((full == saved).sum()), "of", len(y))
rows = []
for name, off in (("all circuits as trained", ""), ("query and key circuits off (uniform attention)", "QK"), ("query, key, and value circuits off", "QKV"),
                  ("feed-forward circuit off", "F"), ("all four circuits off", "QKVF")):
    p = labels(off)
    d = bacc(p, W) - bacc(full, W)
    rows.append(dict(condition=name, bacc=bacc(p), diff=bacc(p) - bacc(full), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), labels_changed=int((p != full).sum())))
pd.DataFrame(rows).to_csv("results/qvit_circuit_ablation.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string())
