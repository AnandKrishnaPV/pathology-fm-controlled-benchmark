"""Statistics of the paper that are derived from the saved result files (run from the repository root, about 10 s).

1. fusion   : paired bootstrap difference in balanced accuracy, fused model minus embedding alone (CRC-VAL-HE-7K)
2. seeds    : paired differences over five seeds with 95% t intervals and Holm-adjusted p values
3. misc     : Hanley-McNeil standard errors of patient-level AUC, training-time ratios, gradient-variance slopes
4. external : external test results at full precision (results/nct_main.csv holds four decimals)
5. heads    : comparisons between the two transformer-head experiments, AUC of QViT, label disagreements
6. graphs   : tiles with too few nuclei for a descriptor or for any graph edge, and nuclei reported in background tiles
7. hardware : both bit orders of the Rigetti run and an output of zero, recomputed from the raw counts
              (needs tok/tok_val_phikon.npy, see tokens.py; without this file the stored values are kept)
8. repeats  : 20 further runs of QViT and its twins with the four maps on and off, from the predicted labels

Usage: python code/paper_statistics.py [tokdir, default tok]
Writes results/fusion_differences.csv, seed_paired_differences.csv, variants_minus_plain.csv, external_test_exact.csv,
and paper_statistics.json
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

out = {}

# 1. fusion minus embedding alone, paired bootstrap over test tiles
z = np.load("results/nct_test_probs.npz")
y = z["y"]; K = 9; n = len(y)
rng = np.random.default_rng(0)
W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(1000)]).astype(np.float32)   # resample weights
tot = np.stack([W[:, y == c].sum(1) for c in range(K)], 1)


def bacc(name, w=None):
    ok = z[name].argmax(1) == y
    if w is None:
        return np.mean([ok[y == c].mean() for c in range(K)])
    return (np.stack([w[:, (y == c) & ok].sum(1) for c in range(K)], 1) / tot).mean(1)


# Bonferroni-level intervals (0.05 / 12) need more resamples
rng2 = np.random.default_rng(1); D2 = {}
for _ in range(10):
    W2 = np.stack([np.bincount(rng2.integers(0, n, n), minlength=n) for _ in range(1000)]).astype(np.float32)
    t2 = np.stack([W2[:, y == c].sum(1) for c in range(K)], 1)
    for nm in z.files:
        if nm != "y" and nm.split("__")[1].split("_p_")[0] in ("vit_in21k", "phikon", "phikon2"):
            ok = z[nm].argmax(1) == y
            D2.setdefault(nm, []).append((np.stack([W2[:, (y == c) & ok].sum(1) for c in range(K)], 1) / t2).mean(1))
D2 = {k: np.concatenate(v) for k, v in D2.items()}
a2 = 100 * 0.05 / 12 / 2
fus = []
for b in ("vit_in21k", "phikon", "phikon2"):
    base, B0 = bacc(f"deep__{b}"), bacc(f"deep__{b}", W)
    for g in ("topo", "hand"):
        for how in ("late", "early"):
            nm = f"{how}__{b}_p_{g}"
            d = bacc(nm, W) - B0
            fus.append(dict(backbone=b, descriptors=g, fusion=how, base=base, diff=bacc(nm) - base,
                            lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                            lo_bonf=np.percentile(D2[nm] - D2[f"deep__{b}"], a2), hi_bonf=np.percentile(D2[nm] - D2[f"deep__{b}"], 100 - a2)))
fus = pd.DataFrame(fus)
mc = pd.read_csv("results/nct_mcnemar.csv")
mc["key"] = mc.fusion
fus["mcnemar_p"] = [float(mc[mc.key == f"{r.fusion}:{r.backbone}+{r.descriptors}"].p_value.iloc[0]) for r in fus.itertuples()]
fus["bonferroni_p"] = (fus.mcnemar_p * len(fus)).clip(upper=1)
fus.to_csv("results/fusion_differences.csv", index=False)
print(fus.round(4).to_string())

# 2. seed-paired differences
crc, msi, q = (pd.read_csv(f"results/{f}.csv") for f in ("topo_crc_main", "topo_msi_main", "qvit_main"))
rows = []


def add(df, col, met, task, pairs, fam):
    for a, b, lab in pairs:
        for bb in ("phikon", "midnight"):
            p = df[df.backbone == bb].pivot_table(index="seed", columns=col, values=met)
            d = (p[a] - p[b]).dropna()
            h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            rows.append(dict(family=fam, task=task, contrast=lab, a=a, b=b, backbone=bb, n=len(d), diff=d.mean(), sd=d.std(ddof=1),
                             lo=d.mean() - h, hi=d.mean() + h, p=stats.ttest_1samp(d, 0).pvalue))


S = [("cell_heat", "cell_heat_shuf", "own cell graph - another tile's graph"), ("cell_heat", "grid_heat", "own cell graph - patch grid"),
     ("topoformer", "plain", "TopoFormer - plain head"), ("stats_feat", "plain", "packing descriptors concatenated - plain head")]
Q = [("quantum", "matched", "QViT - parameter-matched twin"), ("quantum", "same", "QViT - same-shape twin"),
     ("quantum", "ctrans", "QViT - conventional transformer head")]
add(crc, "variant", "bacc", "tissue", S, "structure"); add(msi, "variant", "patient_auc", "msi", S, "structure")
add(q, "model", "bacc", "tissue", Q, "quantum")
r = pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); c = 0
    for i, j in enumerate(o):
        c = max(c, (m - i) * p[j]); adj[j] = min(1, c)
    return adj


r["p_holm"] = np.nan
for f in r.family.unique():
    r.loc[r.family == f, "p_holm"] = holm(r[r.family == f].p.values)
r.to_csv("results/seed_paired_differences.csv", index=False)
print(r.round(4).to_string())

# 2b. every structural variant minus the plain head, all metrics (uncorrected; for the statement on tile-level AUC)
o = []
for df, task, mets in ((crc, "tissue", ("bacc",)), (msi, "msi", ("patient_auc", "auc"))):
    for met in mets:
        for bb in ("phikon", "midnight"):
            p = df[df.backbone == bb].pivot_table(index="seed", columns="variant", values=met)
            for v in p.columns.drop("plain"):
                d = (p[v] - p["plain"]).dropna(); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                o.append(dict(task=task, metric=met, backbone=bb, variant=v, n=len(d), diff=d.mean(), lo=d.mean() - h, hi=d.mean() + h, p=stats.ttest_1samp(d, 0).pvalue))
o = pd.DataFrame(o); o.to_csv("results/variants_minus_plain.csv", index=False)
print(o[(o.lo > 0) | (o.hi < 0)].round(4).to_string())


# 3. misc
def hm(A, n1, n0):
    a, b = A / (2 - A), 2 * A * A / (1 + A)
    return float(np.sqrt((A * (1 - A) + (n1 - 1) * (a - A * A) + (n0 - 1) * (b - A * A)) / (n1 * n0)))


m = msi[msi.variant == "plain"].groupby("backbone").patient_auc.mean()
out["hanley_mcneil_se_plain"] = {k: hm(v, 20, 88) for k, v in m.items()}
sw = pd.read_csv("results/qvit_sweep.csv").groupby(["model", "q"]).train_s.mean().unstack(0)
out["train_time_ratio"] = {int(k): {t: float(v["quantum"] / v[t]) for t in ("matched", "same")} for k, v in sw.iterrows()}
tm = q.groupby(["backbone", "model"]).train_s.mean().unstack(0); out["train_s_main"] = tm.round(1).to_dict()
pl = pd.read_csv("results/qvit_plateau.csv")
out["slope_log2_var_per_qubit"] = {int(L): float(np.polyfit(s.q, np.log2(s.grad_var), 1)[0]) for L, s in pl.groupby("L")}

# 4. external test at full precision (W holds the same resamples as common.bootstrap_ci with seed 0)
from sklearn.metrics import f1_score, roc_auc_score
ext = []
for nm in z.files:
    if nm == "y": continue
    b, l = bacc(nm, W), z[nm].argmax(1)
    ext.append(dict(model=nm.replace("__", ":").replace("_p_", "+"), bacc=bacc(nm), bacc_lo=np.percentile(b, 2.5), bacc_hi=np.percentile(b, 97.5), acc=(l == y).mean(),
                    f1=f1_score(y, l, average="macro"), auc=roc_auc_score(y, z[nm], multi_class="ovr", average="macro")))
ext = pd.DataFrame(ext).set_index("model"); old = pd.read_csv("results/nct_main.csv").set_index("model")
assert set(ext.index) == set(old.index), set(ext.index) ^ set(old.index)
assert (ext - old.loc[ext.index, ext.columns]).abs().max().max() < 1e-4
ext.to_csv("results/external_test_exact.csv")

# 5. transformer heads
def welch(a, b):
    t = stats.ttest_ind(a, b, equal_var=False); c = t.confidence_interval()
    return dict(diff=float(a.mean() - b.mean()), lo=float(c.low), hi=float(c.high), p=float(t.pvalue))


G = lambda k, b, c="bacc": q[(q.model == k) & (q.backbone == b)].sort_values("seed")[c].values
out["plain_head_minus"] = {b: {k: welch(crc[(crc.variant == "plain") & (crc.backbone == b)].bacc.values, G(k, b)) for k in ("quantum", "matched", "same", "ctrans")} for b in ("phikon", "midnight")}
out["plain_head_minus_paired"] = {}
for b_ in ("phikon", "midnight"):
    for k in ("quantum", "ctrans"):
        d = crc[(crc.variant == "plain") & (crc.backbone == b_)].sort_values("seed").bacc.values - G(k, b_); h = stats.t.ppf(.975, 4) * d.std(ddof=1) / 5 ** .5
        out["plain_head_minus_paired"].setdefault(b_, {})[k] = dict(diff=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h), p=float(stats.ttest_1samp(d, 0).pvalue))
out["qvit_minus_unpaired"] = {b_: {k: welch(G("quantum", b_), G(k, b_)) for k in ("matched", "same", "ctrans")} for b_ in ("phikon", "midnight")}
d = G("quantum", "phikon", "auc") - G("ctrans", "phikon", "auc"); h = stats.t.ppf(.975, 4) * d.std(ddof=1) / 5 ** .5
out["auc_qvit_minus_conventional_phikon"] = dict(diff=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h))
out["qvit_ahead_of_matched_twin_seeds"] = {b: int((G("quantum", b) > G("matched", b)).sum()) for b in ("phikon", "midnight")}
zq = np.load("results/qvit_test_probs.npz")
out["labels_differing_from_qvit_seed0"] = {b: {k: int((zq[f"{b}__quantum"].argmax(1) != zq[f"{b}__{k}"].argmax(1)).sum()) for k in ("matched", "same", "ctrans", "linear")} for b in ("phikon", "midnight")}
cv = pd.read_csv("results/qvit_curves.csv"); out["linear_probe_phikon_by_tiles_per_class"] = cv[cv.model == "linear"].groupby("n_per_class").bacc.mean().round(5).to_dict()

# 8. 20 further runs of the main setting: replication and switch-off test, from the raw predicted labels
zf_ = np.load("results/qvit_repeat_preds.npz"); yf = zf_["y"].astype(int); assert np.array_equal(yf, y.astype(int))
rec = lambda P: np.array([np.mean([(p[yf == c] == c).mean() for c in range(K)]) for p in P])


def paired(d):
    h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return dict(diff=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h), min=float(d.min()), max=float(d.max()), higher=int((d > 0).sum()), p=float(stats.ttest_1samp(d, 0).pvalue))


FR = {"heads": {}, "qvit_minus": {}}
for b_ in ("phikon", "midnight"):
    on = {k: rec(zf_[f"{b_}__{k}"]) for k in ("quantum", "matched", "same")}
    FR["heads"][b_] = {k: dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), n=len(v),
                               off={o: dict(paired(rec(zf_[f"{b_}__{k}__off_{o}"]) - v), labels=float((zf_[f"{b_}__{k}__off_{o}"] != zf_[f"{b_}__{k}"]).sum(1).mean()))
                                    for o in ("QKVF", "QK", "F")}) for k, v in on.items()}
    FR["qvit_minus"][b_] = {k: dict(paired(on["quantum"] - on[k]), welch=welch(on["quantum"], on[k])) for k in ("matched", "same")}
ks = [(b_, k) for b_ in ("phikon", "midnight") for k in ("matched", "same")]
for (b_, k), v in zip(ks, holm([FR["qvit_minus"][b_][k]["p"] for b_, k in ks])): FR["qvit_minus"][b_][k]["p_holm"] = float(v)
out["further_runs"] = FR

# 6. sparse tiles
from scipy.spatial import Delaunay
sys.path.insert(0, "code")
from common import labels_from_paths
out["graphs"] = {}
for nm in ("nct", "val", "msi_train", "msi_test"):
    C = np.load(f"features/{nm}_graph_centroids.npz"); keys = sorted(C.files, key=lambda k: int(k.split("_")[1])); cnt, none, inside, total = [], 0, 0.0, 0.0
    for k in keys:
        P = np.asarray(C[k], float).reshape(-1, 2); cnt.append(len(P)); e = 0
        if len(P) >= 3:
            try:
                ip, ix = Delaunay(P).vertex_neighbor_vertices
                i, j = np.repeat(np.arange(len(P)), np.diff(ip)), ix
                i, j = i[j > i], j[j > i]; dist = np.hypot(*(P[i] - P[j]).T); keep = dist <= 30; i, j, dist = i[keep], j[keep], dist[keep]; e = len(dist)
                reg = (np.clip(P[:, 1] // 28, 0, 3) * 4 + np.clip(P[:, 0] // 28, 0, 3)).astype(int); w = np.exp(-dist ** 2 / 200); total += w.sum(); inside += w[reg[i] == reg[j]].sum()
            except Exception:
                pass
        none += e == 0
    cnt = np.array(cnt); g = dict(tiles=len(cnt), below6=float((cnt < 6).mean()), below4=float((cnt < 4).mean()), no_edge=int(none), no_edge_share=none / len(cnt), weight_inside_regions=inside / total)
    if nm in ("nct", "val"): g["median_background"] = float(np.median(cnt[labels_from_paths([l.strip() for l in open(f"features/{nm}_paths.txt")]) == 1]))
    out["graphs"][nm] = g

TOK = sys.argv[1] if len(sys.argv) > 1 else "tok"
# 7. hardware run: both bit orders, and an output of zero
if os.path.exists(f"{TOK}/tok_val_phikon.npy"):
    import torch
    from qvit import EncoderHead
    H = "results/qbraid_aws_rigetti_qpu_cepheus-1-108q"
    R, S_ = json.load(open(H + "_raw_counts.json")), json.load(open(H + "_summary.json"))
    X = torch.from_numpy(np.load(f"{TOK}/tok_val_phikon.npy", mmap_mode="r")[S_["tile_index"][0]].astype(np.float32))[None]
    net = EncoderHead(X.shape[-1], 8, 2, "quantum"); net.load_state_dict(torch.load("results/qvit8_phikon_seed0.pt", map_location="cpu", weights_only=True), strict=False); net.eval()
    with torch.no_grad():
        zf = net.front(X); sim = {k: getattr(net, k)(zf)[0].numpy() for k in "QKV"}
    s_ = np.concatenate([sim[k].ravel() for k in "QKV"]); hw = {}


    def prob(o):
        with torch.no_grad():
            Q_, K_, V_ = (torch.tensor(o[k], dtype=torch.float32)[None] for k in "QKV")
            h_ = zf + torch.softmax(Q_ @ K_.transpose(1, 2) * net.tau, -1) @ V_; h_ = h_ + net.F(h_)
            p_ = torch.softmax(net.out(net.norm(h_).mean(1)), -1)[0]
        return [int(p_.argmax()), float(p_.max())]


    for order in ("little", "big"):
        o = {k: np.zeros((17, 8)) for k in "QKV"}
        for t, c in zip(R["tasks"], R["counts"]):
            a = np.zeros((len(t), 8))
            for bits, v in c.items():
                b = bits.replace(" ", "")[-len(t) * 8:]; b = b[::-1] if order == "little" else b
                a += v * (1 - 2 * np.array([int(x) for x in b]).reshape(-1, 8))
            for row, i in enumerate(t): o[R["index"][i][0]][R["index"][i][1]] = a[row] / sum(c.values())
        v = np.concatenate([o[k].ravel() for k in "QKV"]); hw[order] = dict(r=float(np.corrcoef(v, s_)[0, 1]), mae=float(np.abs(v - s_).mean()), prediction=prob(o))
    out["hardware"] = dict(bit_orders=hw, zeros=dict(mae=float(np.abs(s_).mean()), prediction=prob({k: np.zeros((17, 8)) for k in "QKV"})), simulation=prob(sim))
elif os.path.exists("results/paper_statistics.json"):
    out["hardware"] = json.load(open("results/paper_statistics.json"))["hardware"]
    print("hardware section: no tokens in", TOK, "- the stored values are kept")
json.dump(out, open("results/paper_statistics.json", "w"), indent=1)
print(json.dumps(out, indent=1))
