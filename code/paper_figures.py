"""Figures of the paper and its supplement, drawn from the saved results at final size (174 mm wide, 8 pt lettering).

Run from the repository root, after paper_statistics.py:  python code/paper_figures.py [fig1 fig2 ... figS5]
Fig. 1, Fig. 2, and Fig. S1 also show example tiles and need the image data (download_data.sh).
Writes figures/Fig<n>.eps (vector art) or .tif (600 dpi, art with photographs), and previews in figures/preview
"""
import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Circle, Arc, Rectangle, Patch
from matplotlib.lines import Line2D
from PIL import Image
from scipy.spatial import Delaunay, cKDTree

for f in ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf", "Arial Bold Italic.ttf"):
    if os.path.exists("/System/Library/Fonts/Supplemental/" + f):                    # macOS; elsewhere an installed Arial is used
        fm.fontManager.addfont("/System/Library/Fonts/Supplemental/" + f)
FONT = "Arial" if any(f.name == "Arial" for f in fm.fontManager.ttflist) else "DejaVu Sans"
INK, MUTE, GRID = "#1a1a1a", "#4d4d4d", "#dedede"
BLUE, ORANGE, GREEN, PURPLE, GRAY = "#1a62c4", "#d4570b", "#009063", "#7146c4", "#6b6b6b"
plt.rcParams.update({
    "font.family": FONT, "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": MUTE, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": FONT,
    "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold", "mathtext.fallback": "stix", "savefig.facecolor": "white"})
MM = 1 / 25.4
W = 174.0
OUT = "figures"
os.makedirs(OUT + "/preview", exist_ok=True)
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


def figure(h):
    return plt.figure(figsize=(W * MM, h * MM))


def axes(fig, x, y, w, h, **k):
    """Axes placed in millimeters from the lower left corner of the figure."""
    FW, FH = fig.get_size_inches() / MM
    return fig.add_axes([x / FW, y / FH, w / FW, h / FH], **k)


def letter(fig, x, y, s):
    FW, FH = fig.get_size_inches() / MM
    fig.text(x / FW, y / FH, s, fontsize=10, fontweight="bold", ha="left", va="top")


def save(fig, name, photo=False):
    p = f"{OUT}/preview/{name}"
    fig.savefig(p + ".png", dpi=300); fig.savefig(p + ".pdf", dpi=600)
    if not name.startswith("FigS"):
        if photo:
            tmp = p + "_600.png"
            fig.savefig(tmp, dpi=600)
            Image.open(tmp).convert("RGB").save(f"{OUT}/{name}.tif", compression="tiff_lzw", dpi=(600, 600))
            os.remove(tmp)
        else:
            fig.savefig(f"{OUT}/{name}.eps")
    plt.close(fig)
    print("ok", name)


def box(ax, x, y, w, h, text, fc="white", ec=MUTE, tc=INK, lw=0.8, fs=8, **k):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs, zorder=3, linespacing=1.25, **k)


def arrow(ax, x0, y0, x1, y1, col=INK, lw=0.8):
    ax.annotate("", (x1, y1), (x0, y0), zorder=1, arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", color=col, lw=lw,
                                                                   shrinkA=0, shrinkB=0))


def canvas(fig, x, y, w, h):
    a = axes(fig, x, y, w, h); a.set_xlim(0, w); a.set_ylim(0, h); a.axis("off")
    return a


def val_tiles():
    return [l.strip() for l in open("features/val_paths.txt")], np.load("features/val_graph_centroids.npz")


def tile_of(cls, k=0):
    """Tile of a class whose nucleus count is closest to the class median (k-th closest)."""
    paths, C = val_tiles()
    idx = [i for i, p in enumerate(paths) if f"/{cls}/" in p]
    n = np.array([len(C[f"arr_{i}"]) for i in idx[:400]])
    i = idx[int(np.argsort(np.abs(n - np.median(n)), kind="stable")[k])]
    return np.asarray(Image.open(paths[i]).convert("RGB")), C[f"arr_{i}"], i


def edges(P, cut=30.0):
    t = Delaunay(P).simplices
    e = np.unique(np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [0, 2]]]), 1), axis=0)
    return e[np.hypot(*(P[e[:, 0]] - P[e[:, 1]]).T) <= cut]


def scale_bar(ax, um=25, px_per_um=2.0, size=224, col="white", left=False):
    L = um * px_per_um
    if left:
        ax.add_patch(Rectangle((8, size - 24), L + 8, 16, fc="black", ec="none", zorder=5))
        ax.plot([12, 12 + L], [size - 16] * 2, color=col, lw=1.8, solid_capstyle="butt", zorder=7)
        return
    ax.plot([size - 12 - L, size - 12], [size - 14] * 2, color="black", lw=3.2, solid_capstyle="butt", zorder=6)
    ax.plot([size - 12 - L, size - 12], [size - 14] * 2, color=col, lw=1.8, solid_capstyle="butt", zorder=7)


# ---------------------------------------------------------------- Fig. 1: study design and the graph controls
def fig1():
    H = 128
    fig = figure(H)
    a = canvas(fig, 0, 50, W, 78)
    letter(fig, 0.5, H - 0.5, "a")
    im, P, _ = tile_of("NORM", 3)
    t = axes(fig, 4, 50 + 27, 22, 22); t.imshow(im); t.set_xticks([]); t.set_yticks([]); scale_bar(t)
    for s in t.spines.values():
        s.set_visible(True)
    a.text(15, 24.6, "H&E tile", ha="center", va="top")
    box(a, 33, 25, 27, 26, "Frozen\nfoundation\nmodel\n(Phikon,\nPhikon-v2, or\nMidnight)", fc="#efefef", ec=GRAY)
    arrow(a, 26.8, 38, 32.4, 38)
    a.text(92, 73.5, "Added component", ha="center", va="center", fontweight="bold")
    a.text(146, 73.5, "Control: only the component removed", ha="center", va="center", fontweight="bold")
    rows = [(55, ORANGE, "#fdf0e7", "Descriptor fusion\n72 nuclear descriptors\njoined to the embedding", "Embedding alone\n(and a color-only model\nwithout nuclei)"),
            (33.5, BLUE, "#e9f1fc", "Cell-graph attention bias\nheat diffusion on the graph\nof the tile (TopoFormer)", "Graph of another tile,\npatch grid without nuclei,\nor no bias"),
            (12, PURPLE, "#f1ecfb", "Quantum attention head\ncircuits compute the\nattention maps (QViT)", "Classical twin of the same\nshape or of matched\nparameter count")]
    for y, c, tint, s1, s2 in rows:
        box(a, 70, y, 44, 15, s1, fc=tint, ec=c, lw=1.2)
        box(a, 124, y, 44, 15, s2, fc="white", ec=c, lw=1.2)
        a.text(119, y + 7.5, "vs", ha="center", va="center", style="italic", color=MUTE)
        a.plot([65, 65], [38, y + 7.5], color=INK, lw=0.8); arrow(a, 65, y + 7.5, 69.4, y + 7.5)
    a.plot([60, 65], [38, 38], color=INK, lw=0.8)
    # b-d: what the attention bias sees
    im2, P2, _ = tile_of("STR", 5)
    xs = [12, 66, 120]
    labs = ["Graph of the tile", "Graph of another tile", "Patch grid"]
    for k, x in enumerate(xs):
        s = axes(fig, x, 6.5, 44, 44); s.imshow(im); s.set_xlim(0, 224); s.set_ylim(224, 0)
        s.set_xticks([]); s.set_yticks([])
        for sp in s.spines.values():
            sp.set_visible(True)
        for g in (56, 112, 168):
            s.axvline(g, color="white", lw=0.9, zorder=2); s.axhline(g, color="white", lw=0.9, zorder=2)
        if k < 2:
            Q = P if k == 0 else P2
            px = Q / 0.5
            for i, j in edges(Q):
                s.plot(px[[i, j], 0], px[[i, j], 1], color="#0b3d91" if k == 0 else "#8f3500", lw=1.0, zorder=3)
            s.scatter(px[:, 0], px[:, 1], s=9, c="#1a62c4" if k == 0 else "#d4570b", edgecolors="white", linewidths=0.5, zorder=4)
        else:
            c = np.array([[28 + 56 * u, 28 + 56 * v] for v in range(4) for u in range(4)])
            for i in range(16):
                for j in (i + 1, i + 4):
                    if j < 16 and not (j == i + 1 and i % 4 == 3):
                        s.plot(c[[i, j], 0], c[[i, j], 1], color=INK, lw=1.2, zorder=3)
            s.scatter(c[:, 0], c[:, 1], s=26, c=INK, marker="s", edgecolors="white", linewidths=0.6, zorder=4)
        bar = 44 * 50 / 224
        fig.add_artist(plt.Line2D([(x + 44 - bar) / W, (x + 44) / W], [3.3 / H] * 2, color=INK, lw=2.2, solid_capstyle="butt"))
        letter(fig, x - 5.5, 51, "bcd"[k])
        fig.text(x / W, 4.6 / H, labs[k], ha="left", va="top")
    save(fig, "Fig1", photo=True)


# ---------------------------------------------------------------- Fig. 2: descriptor pipeline
def fig2():
    from ripser import ripser
    H = 109
    fig = figure(H)
    names = {"TUM": "Tumor epithelium", "NORM": "Normal mucosa", "LYM": "Lymphocytes"}
    heads = ["H&E tile", "Nuclei", "Delaunay graph", "Laplacian spectrum", "Persistence diagram"]
    X = [8, 38, 68, 109, 146]
    for r, cls in enumerate(("TUM", "NORM", "LYM")):
        im, P, _ = tile_of(cls, 0)
        px = P / 0.5
        y = 75 - 33.5 * r
        ax = [axes(fig, x, y, 27, 27) for x in X[:3]] + [axes(fig, X[3], y + 1.5, 25, 24), axes(fig, X[4], y + 1.5, 25, 24)]
        for k in range(3):
            ax[k].set_xticks([]); ax[k].set_yticks([]); ax[k].set_xlim(0, 224); ax[k].set_ylim(224, 0); ax[k].set_aspect("equal")
            for sp in ax[k].spines.values():
                sp.set_visible(True)
        ax[0].imshow(im); scale_bar(ax[0]); ax[0].set_ylabel(names[cls], labelpad=3)
        ax[1].imshow(im); ax[1].scatter(px[:, 0], px[:, 1], s=5, c="#ffe600", edgecolors="black", linewidths=0.4)
        tri = Delaunay(P)
        ax[2].triplot(px[:, 0], px[:, 1], tri.simplices, lw=0.5, color=BLUE)
        ax[2].scatter(px[:, 0], px[:, 1], s=4, c=INK, linewidths=0)
        k = 5
        _, j = cKDTree(P).query(P, k=k + 1)
        A = np.zeros((len(P), len(P))); A[np.repeat(np.arange(len(P)), k), j[:, 1:].ravel()] = 1; A = np.maximum(A, A.T)
        d = A.sum(1)
        lam = np.linalg.eigvalsh(np.eye(len(P)) - A / np.sqrt(np.outer(d, d)))
        ax[3].hist(lam, bins=np.linspace(0, 2, 21), color=GREEN, edgecolor="white", linewidth=0.3)
        ax[3].yaxis.set_major_locator(plt.MaxNLocator(4, integer=True)); ax[3].set_ylabel("Count", labelpad=2); ax[3].set_xticks([0, 1, 2]); ax[3].set_xlim(0, 2)
        dg = ripser(P, maxdim=1)["dgms"]
        h0 = dg[0][np.isfinite(dg[0][:, 1])]
        m = max(h0[:, 1].max(), dg[1][:, 1].max() if len(dg[1]) else 1) * 1.08
        ax[4].plot([0, m], [0, m], color=GRAY, lw=0.6, ls=(0, (2, 2)))
        ax[4].scatter(np.zeros(len(h0)), h0[:, 1], s=9, c=BLUE, marker="o", linewidths=0, label="$H_0$", clip_on=False, zorder=3)
        ax[4].scatter(dg[1][:, 0], dg[1][:, 1], s=11, c=ORANGE, marker="^", linewidths=0, label="$H_1$", zorder=3)
        ax[4].set_xlim(0, m); ax[4].set_ylim(0, m); ax[4].set_ylabel("Death (µm)", labelpad=2)
        if r == 0:
            ax[4].legend(loc="lower right", handletextpad=0.1, borderaxespad=0.1, labelspacing=0.2)
        if r == 2:
            ax[3].set_xlabel("Eigenvalue", labelpad=2); ax[4].set_xlabel("Birth (µm)", labelpad=2)
        print(cls, len(P), "nuclei")
    for i, (x, h) in enumerate(zip([8, 38, 68, 101, 137.5], heads)):
        letter(fig, x, H - 0.8, "abcde"[i]); fig.text((x + 4) / W, (H - 1.3) / H, h, va="top", ha="left")
    save(fig, "Fig2", photo=True)


# ---------------------------------------------------------------- Fig. 3: descriptors and fusion
def fig4():
    d = pd.read_csv("results/external_test_exact.csv").set_index("model")   # full precision; results/nct_main.csv is rounded
    fu = pd.read_csv("results/fusion_differences.csv")
    H = 84
    fig = figure(H)
    rows = [("hand:spectral", "Laplacian spectrum (21)"), ("hand:ph", "Persistent homology (18)"), ("hand:graph", "Graph statistics (25)"),
            ("hand:topo", "All topology (64)"), ("hand:morph", "Nuclear morphology (8)"), ("hand:hand", "All handcrafted (72)"),
            ("hand:colour", "Color only (36)"), ("deep:vit_in21k", "ViT-B/16, ImageNet"), ("deep:phikon2", "Phikon-v2"), ("deep:phikon", "Phikon")]
    a = axes(fig, 40, 13, 42, 66)
    y = np.arange(len(rows))[::-1]
    for yy, (m, lab) in zip(y, rows):
        c, mk = (GRAY, "s") if m == "hand:colour" else (ORANGE, "o") if m.startswith("hand") else (BLUE, "D")
        r = d.loc[m]
        a.errorbar(r.bacc, yy, xerr=[[r.bacc - r.bacc_lo], [r.bacc_hi - r.bacc]], fmt=mk, color=c, ms=4.2, elinewidth=1, capsize=2, capthick=0.8)
        a.text(1.02, yy, f"{r.bacc:.3f}", va="center", ha="left")
    a.axvline(1 / 9, color=GRAY, lw=0.8, ls=(0, (3, 2))); a.text(0.125, 0.0, "chance", color=MUTE, va="center")
    a.set_yticks(y); a.set_yticklabels([l for _, l in rows]); a.set_xlim(0.08, 1.0); a.set_ylim(-0.6, 9.6)
    a.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0]); a.grid(axis="x"); a.set_xlabel("Balanced accuracy, external test set")
    letter(fig, 0.5, H - 0.5, "a")
    b = axes(fig, 127, 13, 44, 66)
    names = {"vit_in21k": "ViT-B/16, ImageNet", "phikon2": "Phikon-v2", "phikon": "Phikon"}
    yy, ticks, labs = 14.0, [], []
    for bb in ("vit_in21k", "phikon2", "phikon"):
        b.text(-0.045, yy, names[bb], transform=b.get_yaxis_transform(), ha="right", va="center", fontweight="bold")
        yy -= 1
        for g, gl in (("topo", "Topology"), ("hand", "All handcrafted")):
            for how in ("late", "early"):
                r = fu[(fu.backbone == bb) & (fu.descriptors == g) & (fu.fusion == how)].iloc[0]
                v = 100 * r[["diff", "lo", "hi"]].astype(float)
                b.errorbar(v["diff"], yy, xerr=[[v["diff"] - v["lo"]], [v["hi"] - v["diff"]]], fmt="o" if how == "late" else "^", color=BLUE,
                           mfc=BLUE if how == "early" else "white", ms=4.4, mew=1, elinewidth=1, capsize=2, capthick=0.8)
                ticks.append(yy); labs.append(f"{gl}, {how}"); yy -= 1
    b.axvline(0, color=INK, lw=0.8)
    b.set_yticks(ticks); b.set_yticklabels(labs); b.set_ylim(-0.6, 14.6); b.set_xlim(-0.65, 0.65); b.set_xticks([-0.5, 0, 0.5]); b.grid(axis="x")
    b.set_xlabel("Change after fusion (percentage points)")
    letter(fig, 95, H - 0.5, "b")
    save(fig, "Fig4")


# ---------------------------------------------------------------- Fig. 4: attention heads with nuclear structure
def fig5():
    ORDER = ["plain", "grid_heat", "cell_heat", "cell_heat_shuf", "stats_feat", "stats_token", "cross_fusion", "topoformer"]
    LAB = {"plain": "Plain head", "grid_heat": "Heat bias, patch grid", "cell_heat": "Heat bias, graph of the tile",
           "cell_heat_shuf": "Heat bias, graph of another tile", "stats_feat": "Packing, concatenated", "stats_token": "Packing, in tokens",
           "cross_fusion": "Packing, cross-attention", "topoformer": "TopoFormer"}
    crc, msi = pd.read_csv("results/topo_crc_main.csv"), pd.read_csv("results/topo_msi_main.csv")
    sd = pd.read_csv("results/seed_paired_differences.csv")
    BB = {"phikon": (BLUE, "o", "Phikon"), "midnight": (ORANGE, "s", "Midnight")}
    H = 138
    fig = figure(H)
    y = np.arange(8)[::-1]
    for k, (df, met, x, xl, xlim) in enumerate(((crc, "bacc", 47, "Balanced accuracy, external test set", (0.925, 0.965)),
                                              (msi, "patient_auc", 115, "Patient-level AUC, 108 test patients", (0.76, 0.93)))):
        a = axes(fig, x, 81, 55, 49)
        for j, (bb, (c, mk, nm)) in enumerate(BB.items()):
            s = df[df.backbone == bb].groupby("variant")[met].agg(["mean", "std"]).reindex(ORDER)
            a.axvline(s.loc["plain", "mean"], color=c, lw=0.8, ls=(0, (3, 2)), zorder=1)
            a.errorbar(s["mean"], y + (0.17 if j == 0 else -0.17), xerr=s["std"], fmt=mk, color=c, ms=4.2, elinewidth=1, capsize=1.8, capthick=0.8, label=nm)
        a.set_yticks(y); a.set_yticklabels([LAB[v] for v in ORDER] if k == 0 else []); a.set_ylim(-0.6, 7.6); a.set_xlim(*xlim)
        a.grid(axis="x"); a.set_xlabel(xl)
        letter(fig, 0.5 if k == 0 else 109, H - 0.5, "ab"[k])
        if k == 0:
            h, l = a.get_legend_handles_labels()
            fig.legend(h, l, loc="upper center", bbox_to_anchor=(74.5 / W, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.6, borderaxespad=0.1)
    # c: paired differences
    CON = [("own cell graph - another tile's graph", "Own graph − another tile's"), ("own cell graph - patch grid", "Own graph − patch grid"),
           ("TopoFormer - plain head", "TopoFormer − plain head"), ("packing descriptors concatenated - plain head", "Packing − plain head")]
    a = axes(fig, 47, 12, 55, 51)
    yy, ticks, labs = 9.0, [], []
    for task, nm, df, met in (("tissue", "Tissue typing", crc, "bacc"), ("msi", "MSI prediction", msi, "patient_auc")):
        a.text(-0.04, yy, nm, transform=a.get_yaxis_transform(), ha="right", va="center", fontweight="bold"); yy -= 1
        for key, lab in CON:
            for j, (bb, (c, mk, _)) in enumerate(BB.items()):
                r = sd[(sd.task == task) & (sd.contrast == key) & (sd.backbone == bb)].iloc[0]
                o = 0.19 if j == 0 else -0.19
                p = df[df.backbone == bb].pivot_table(index="seed", columns="variant", values=met); d = (p[r.a] - p[r.b]).values
                a.plot(d, np.full(5, yy + o), "o", color="#9a9a9a", ms=1.7, mew=0, zorder=1)
                a.errorbar(r["diff"], yy + o, xerr=[[r["diff"] - r["lo"]], [r["hi"] - r["diff"]]], fmt=mk, color=c, ms=3.8, elinewidth=1, capsize=1.8, capthick=0.8)
            ticks.append(yy); labs.append(lab); yy -= 1
    a.axvline(0, color=INK, lw=0.8); a.set_yticks(ticks); a.set_yticklabels(labs); a.set_ylim(-0.6, 9.6); a.set_xlim(-0.065, 0.065)
    a.set_xticks([-0.05, 0, 0.05]); a.grid(axis="x"); a.set_xlabel("Paired difference (95% CI)")
    letter(fig, 0.5, 67.5, "c")
    # d: few labels
    a = axes(fig, 120, 12, 50, 51)
    cu = pd.read_csv("results/topo_msi_curves.csv")
    full = msi[msi.backbone == "phikon"].groupby("variant").patient_auc.agg(["mean", "std"])
    for i, (v, c, mk, mf, ls) in enumerate((("plain", MUTE, "o", MUTE, "-"), ("cell_heat", BLUE, "s", "white", "--"), ("topoformer", BLUE, "^", BLUE, "-"))):
        s = cu[cu.variant == v].groupby("n_per_class").patient_auc.agg(["mean", "std"])
        x = np.array([0, 1, 2]) + (i - 1) * 0.07
        a.errorbar(x, s["mean"], s["std"], color=c, marker=mk, mfc=mf, ms=4.4, lw=1.2, ls=ls, elinewidth=0.9, capsize=1.8, capthick=0.8, label=LAB[v])
        a.errorbar([3.1 + (i - 1) * 0.07], [full.loc[v, "mean"]], [full.loc[v, "std"]], color=c, marker=mk, mfc=mf, ms=4.4, ls="none", elinewidth=0.9, capsize=1.8, capthick=0.8)
    a.set_xticks([0, 1, 2, 3.1]); a.set_xticklabels(["10", "50", "250", "All"]); a.set_xlim(-0.3, 3.45); a.set_ylim(0.64, 1.0); a.set_yticks([0.65, 0.75, 0.85, 0.95]); a.grid(axis="y")
    a.set_xlabel("Training tiles per class"); a.set_ylabel("Patient-level AUC, MSI (Phikon)"); a.legend(loc="upper left", handlelength=2.2, borderaxespad=0.1, labelspacing=0.25)
    letter(fig, 106, 67.5, "d")
    save(fig, "Fig5")


# ---------------------------------------------------------------- Fig. 5: quantum attention head
def fig3():
    H = 134
    fig = figure(H)
    a = canvas(fig, 0, 86, W, 46)
    letter(fig, 0.5, H - 0.5, "a")
    TP, TG, TB = "#ece5fa", "#e0f3ec", "#efefef"
    box(a, 4, 12, 26, 20, "17 frozen tokens\n(class token and\n4 × 4 pooled\npatch tokens)", fc=TB, ec=GRAY)
    box(a, 36, 12, 21, 20, "Layer norm,\nlinear map\nto $q$ = 8", fc="white")
    for lab, y in (("Circuit for\nqueries", 32), ("Circuit for\nkeys", 17), ("Circuit for\nvalues", 2)):
        box(a, 64, y, 21, 10, lab, fc=TP, ec=PURPLE, lw=1.2)
        arrow(a, 57.4, 22, 63.5, y + 5); arrow(a, 85.4, y + 5, 91.5, 22)
    box(a, 92, 12, 21, 20, "Attention,\nresidual\nconnection", fc="white")
    box(a, 120, 12, 21, 20, "Circuit for\nfeed-forward\nmap, residual", fc=TP, ec=PURPLE, lw=1.2)
    box(a, 148, 12, 23, 20, "Layer norm,\nmean of tokens,\nlinear classifier", fc="white")
    for x0, x1 in ((30.4, 35.5), (113.4, 119.5), (141.4, 147.5)):
        arrow(a, x0, 22, x1, 22)
    # b: interchangeable sub-layers
    a = canvas(fig, 0, 59, W, 25)
    letter(fig, 0.5, 82, "b")
    for x, fc, ec, s in ((6, TP, PURPLE, "Quantum circuit\n32 angles, 24 of which\naffect the output"),
                         (63, "white", GREEN, "Twin of the same shape\n$\\tanh(Wz + b)$, $W$ is $q \\times q$\n72 parameters"),
                         (120, TG, GREEN, "Parameter-matched twin\n$\\tanh(W_2 W_1 z + b)$, rank 1\n24 parameters")):
        box(a, x, 3, 48, 15, s, fc=fc, ec=ec, lw=1.2)
    for x in (58.5, 115.5):
        a.text(x, 10.5, "or", ha="center", va="center", style="italic", color=MUTE)
    # c: one circuit, q = 4 drawn
    a = canvas(fig, 0, 0, W, 57)
    letter(fig, 0.5, 56, "c")
    q = 4
    Y = lambda k: 41 - 9.5 * k

    def region(x0, x1, col, title):
        a.add_patch(FancyBboxPatch((x0, 6.5), x1 - x0, 40, boxstyle="round,pad=0,rounding_size=1.5", fc=col, ec="none", zorder=0))
        a.text((x0 + x1) / 2, 48.2, title, ha="center", va="bottom")

    region(16, 39, "#fdeee3", "Angle encoding"); region(42, 133, "#f1ecfb", "Trainable layer, repeated $L$ = 2 times"); region(136, 157, "#ececec", "Readout")

    def gate(x, k, s, ec):
        a.add_patch(FancyBboxPatch((x - 7.5, Y(k) - 3), 15, 6, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=ec, lw=1, zorder=3))
        a.text(x, Y(k) - 0.1, s, ha="center", va="center", zorder=4)

    for k in range(q):
        a.plot([14, 151], [Y(k)] * 2, color=INK, lw=0.8, zorder=1)
        a.text(12.5, Y(k), "$|0\\rangle$", ha="right", va="center")
        gate(27.5, k, f"$R_Y(a_{k})$", ORANGE); gate(52, k, f"$R_Y(\\theta_{k})$", PURPLE); gate(70, k, f"$R_Z(\\phi_{k})$", PURPLE)
        a.add_patch(FancyBboxPatch((142.5, Y(k) - 3), 8.5, 6, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=MUTE, lw=1, zorder=3))
        a.add_patch(Arc((146.75, Y(k) - 1.6), 5.4, 5, theta1=0, theta2=180, color=INK, lw=0.8, zorder=4))
        a.plot([146.75, 148.9], [Y(k) - 1.6, Y(k) + 1.7], color=INK, lw=0.8, zorder=5)
        a.text(159, Y(k), f"$\\langle Z_{k}\\rangle$", ha="left", va="center")
    for j in range(q):
        x, c, t = 87 + 12.5 * j, j, (j + 1) % q
        a.plot([x, x], [Y(c), Y(t)], color=INK, lw=0.9, zorder=2)
        a.add_patch(Circle((x, Y(c)), 0.95, color=INK, zorder=3))
        a.add_patch(Circle((x, Y(t)), 2, fc="white", ec=INK, lw=0.9, zorder=3))
        a.plot([x - 2, x + 2], [Y(t)] * 2, color=INK, lw=0.9, zorder=4); a.plot([x, x], [Y(t) - 2, Y(t) + 2], color=INK, lw=0.9, zorder=4)
    a.text(27.5, 2.6, "$a_k = \\pi\\,\\tanh(z_k)$", ha="center", va="center"); a.text(61, 2.6, "$2q$ angles per layer", ha="center", va="center")
    a.text(105.7, 2.6, "ring of CNOT gates", ha="center", va="center"); a.text(146.5, 2.6, "$q$ expectation values", ha="center", va="center")
    save(fig, "Fig3")


HEADS = {"linear": ("Linear probe", GRAY, "D", GRAY, ":"), "ctrans": ("Conventional transformer head", INK, "s", INK, "-"),
         "same": ("Classical twin, same shape", GREEN, "^", "white", "--"), "matched": ("Classical twin, parameter-matched", GREEN, "^", GREEN, "-"),
         "quantum": ("QViT (quantum circuits)", PURPLE, "o", PURPLE, "-")}


# ---------------------------------------------------------------- Fig. 6: quantum head against classical heads
def fig6():
    mn, cu, sh = (pd.read_csv(f"results/{f}.csv") for f in ("qvit_main", "qvit_curves", "qvit_shots"))
    H = 80
    fig = figure(H)
    a = axes(fig, 42, 25, 40, 48)
    order = ["linear", "ctrans", "same", "matched", "quantum"]
    y = np.arange(5)[::-1]
    for bb, mk, off, mf in (("phikon", "o", 0.17, None), ("midnight", "s", -0.17, "white")):
        for yy, m in zip(y, order):
            v = mn[(mn.backbone == bb) & (mn.model == m)].bacc
            c = HEADS[m][1]
            a.errorbar(v.mean(), yy + off, xerr=v.std() if len(v) > 1 else 0, fmt=mk, color=c, mfc=mf or c, ms=4.4, mew=1, elinewidth=1, capsize=1.8 if len(v) > 1 else 0, capthick=0.8)
    a.set_yticks(y); a.set_yticklabels(["Linear probe", "Conventional\ntransformer head", "Classical twin,\nsame shape", "Classical twin,\nparameter-matched", "QViT\n(quantum circuits)"], linespacing=1.05)
    a.set_ylim(-0.6, 4.6); a.set_xlim(0.928, 0.968); a.set_xticks([0.93, 0.94, 0.95, 0.96]); a.grid(axis="x")
    a.set_xlabel("Balanced accuracy")
    fig.legend(handles=[Line2D([], [], marker="o", color=INK, ls="none", ms=4.4, label="Phikon"), Line2D([], [], marker="s", color=INK, mfc="white", ls="none", ms=4.4, label="Midnight")],
               loc="lower center", bbox_to_anchor=(34 / W, 0.02), ncol=2, handletextpad=0.1, columnspacing=1.0, borderaxespad=0.2)
    letter(fig, 0.5, H - 0.5, "a")
    b = axes(fig, 99, 25, 35, 48)
    for i, m in enumerate(("linear", "ctrans", "matched", "quantum")):
        lab, c, mk, mf, ls = HEADS[m]
        s = cu[cu.model == m].groupby("n_per_class").bacc.agg(["mean", "std"])
        b.errorbar(np.arange(4) + (i - 1.5) * 0.09, s["mean"], s["std"], color=c, marker=mk, mfc=mf, ms=4.2, lw=1.2, ls=ls, elinewidth=0.9, capsize=1.6, capthick=0.8, label=lab)
    b.set_xticks(range(4)); b.set_xticklabels(["10", "50", "250", "1,500"]); b.set_xlim(-0.4, 3.4); b.set_ylim(0.912, 0.962); b.grid(axis="y")
    b.set_xlabel("Training tiles per class"); b.set_ylabel("Balanced accuracy (Phikon)")
    h, l = b.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(118 / W, 0.0), ncol=2, handlelength=2.2, columnspacing=1.0, labelspacing=0.25, borderaxespad=0.2)
    letter(fig, 85.5, H - 0.5, "b")
    c = axes(fig, 146, 25, 26, 48)
    s = sh.assign(n=sh.shots.astype(str)).groupby("n").bacc.agg(["mean", "std"]).reindex(["10", "100", "1000", "10000", "exact"])
    c.errorbar(range(5), s["mean"], s["std"].fillna(0), color=PURPLE, marker="o", ms=4.2, lw=1.2, elinewidth=0.9, capsize=1.6, capthick=0.8)
    c.set_xticks(range(5)); c.set_xticklabels(["10", "$10^2$", "$10^3$", "$10^4$", "∞"]); c.set_xlim(-0.4, 4.6); c.set_ylim(0.912, 0.962); c.grid(axis="y")
    c.set_xlabel("Shots (∞, exact)")
    letter(fig, 138.5, H - 0.5, "c")
    save(fig, "Fig6")


# ---------------------------------------------------------------- Fig. 7: qubit count, size, cost, trainability
def fig7():
    sw, pl = pd.read_csv("results/qvit_sweep.csv"), pd.read_csv("results/qvit_plateau.csv")
    H = 128
    fig = figure(H)
    pos = {"a": (16, 72), "b": (106, 72), "c": (16, 11), "d": (106, 11)}
    ax = {k: axes(fig, x, y, 64, 44) for k, (x, y) in pos.items()}
    for k, (x, y) in pos.items():
        letter(fig, x - 15.5, y + 49.5, k)
    for i, m in enumerate(("same", "matched", "quantum")):
        lab, c, mk, mf, ls = HEADS[m]
        g = sw[sw.model == m].groupby("q")
        s = g.bacc.agg(["mean", "std"]); x = s.index + (i - 1) * 0.12
        kw = dict(color=c, marker=mk, mfc=mf, ms=4.4, lw=1.2, ls=ls)
        ax["a"].errorbar(x[1:], s["mean"][1:], s["std"][1:], elinewidth=0.9, capsize=1.8, capthick=0.8, label=lab, **kw)
        ax["b"].plot(s.index, g.core_params.first(), label=lab, **kw)
        ax["c"].plot(s.index, g.train_s.mean(), label=lab, **kw)
    ax["a"].set_ylim(0.898, 0.962); ax["a"].set_ylabel("Balanced accuracy (Phikon)")
    ax["a"].annotate("< 0.4", (2, 0.8985), xytext=(2, 0.9075), ha="center", va="bottom", arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", color=INK, lw=0.8, shrinkA=1, shrinkB=0))
    h, l = ax["b"].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=2.6, columnspacing=2.2, borderaxespad=0.3)
    ax["b"].set_yscale("log"); ax["b"].set_ylabel("Parameters in the four maps"); ax["b"].set_yticks([30, 100, 300]); ax["b"].set_yticklabels(["30", "100", "300"])
    ax["c"].set_yscale("log"); ax["c"].set_ylabel("Training time per run (s)"); ax["c"].set_ylim(8, 9000); ax["c"].set_yticks([10, 100, 1000]); ax["c"].set_yticklabels(["10", "100", "1,000"])
    for v, q, t in ((231, 8, "231 s"), (3290, 12, "3,290 s")):
        ax["c"].annotate(t, (q, v), textcoords="offset points", xytext=(-5, 5), ha="right")
    for L, mk, mf, ls in ((2, "o", PURPLE, "-"), (8, "s", "white", "--")):
        s = pl[pl.L == L]
        ax["d"].semilogy(s.q, s.grad_var, color=PURPLE, marker=mk, mfc=mf, ms=4.4, lw=1.2, ls=ls, label=f"{L} circuit layers")
    ax["d"].set_ylabel("Variance of the gradient"); ax["d"].legend(loc="upper right", handlelength=2.4, borderaxespad=0.2)
    for k, x in ax.items():
        x.set_xticks([2, 4, 6, 8, 10, 12]); x.set_xlim(1.4, 12.6); x.grid(axis="y"); x.minorticks_off(); x.set_xlabel("Number of qubits")
    save(fig, "Fig7")


# ---------------------------------------------------------------- supplementary figures
def figS2():
    ex = json.load(open("results/nct_extras.json"))["confusion"]
    H = 184
    fig = figure(H)
    for k, (m, pos) in enumerate((("hand:hand", (15, 108)), ("hand:colour", (105, 108)), ("deep:phikon", (15, 18)), ("early:phikon+topo", (105, 18)))):
        cm = np.array(ex[m], float); cm /= cm.sum(1, keepdims=True)
        a = axes(fig, *pos, 68, 68)
        a.imshow(cm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(9):
            for j in range(9):
                a.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > 0.55 else INK)
        a.set_xticks(range(9)); a.set_yticks(range(9)); a.set_xticklabels(CLASSES, rotation=90); a.set_yticklabels(CLASSES); a.tick_params(length=0)
        for s in a.spines.values():
            s.set_visible(False)
        if k > 1:
            a.set_xlabel("Predicted class")
        if k % 2 == 0:
            a.set_ylabel("True class")
        letter(fig, pos[0] - 13.5, pos[1] + 73, "abcd"[k])
    save(fig, "FigS2")


def figS1():
    pairs, g, split = pd.read_csv("results/lc_audit_pairs.csv"), pd.read_csv("results/lc_groups.csv"), pd.read_csv("results/lc_split_results.csv")
    thr = json.load(open("results/lc_audit_summary.json"))["inlier_threshold"]
    ft = pd.read_csv("results/lc_finetune.csv")
    H = 142
    fig = figure(H)
    a = axes(fig, 16, 92, 38, 42)
    a.hist(pairs.inliers.clip(upper=300), bins=np.arange(0, 305, 5), color=GRAY); a.set_yscale("log")
    a.axvline(thr, color=ORANGE, lw=1.2); a.text(thr + 8, 0.97, "threshold", transform=a.get_xaxis_transform(), va="top", color=INK)
    a.set_xlabel("RANSAC inliers"); a.set_ylabel("Candidate pairs"); letter(fig, 0.5, H - 0.5, "a")
    b = axes(fig, 70, 92, 30, 42)
    sizes = g.groupby("group").size()
    b.hist(sizes, bins=np.arange(0.5, sizes.max() + 1.5, 2), color=BLUE); b.set_xlabel("Images per group"); b.set_ylabel("Source groups"); letter(fig, 57, H - 0.5, "b")
    med = int(sizes.median()); gid = sizes[sizes == med].index[0]; ps = g[g.group == gid].path.tolist()[:8]
    t = [np.asarray(Image.open(p).convert("RGB").resize((240, 240))) for p in ps]
    c = axes(fig, 109, 99, 63, 31.5); c.imshow(np.vstack([np.hstack(t[:4]), np.hstack(t[4:8])])); c.axis("off")
    for k in (240, 480, 720):
        c.axvline(k - 0.5, color="white", lw=1)
    c.axhline(239.5, color="white", lw=1); letter(fig, 104, H - 0.5, "c")
    sm = split.groupby(["features", "clf", "protocol"]).acc.agg(["mean", "std"]).reset_index()
    order = [("deep:vit_in21k", "1nn", "ViT-B/16, ImageNet, nearest neighbor"), ("deep:vit_in21k", "logreg", "ViT-B/16, ImageNet, logistic"),
             ("deep:phikon", "1nn", "Phikon, nearest neighbor"), ("deep:phikon", "logreg", "Phikon, logistic"),
             ("deep:phikon2", "1nn", "Phikon-v2, nearest neighbor"), ("deep:phikon2", "logreg", "Phikon-v2, logistic"),
             ("hand:topo", "hgb", "Topology descriptors, boosting"), ("hand:all", "hgb", "All handcrafted, boosting"), ("hand:colour", "hgb", "Color only, boosting"),
             ("ft", "", "ResNet-18, fine-tuned")]
    d = axes(fig, 62, 13, 74, 64)
    y = np.arange(len(order))[::-1] * 1.0
    for k, (pr, col, mk, mf, lab) in enumerate((("random", GRAY, "o", GRAY, "Random split"), ("grouped", BLUE, "s", BLUE, "Grouped split (this study)"),
                                               ("grouped_ref", BLUE, "D", "white", "Grouped split (LC25000-clean)"))):
        for yy, (f, cl, _) in zip(y, order):
            if f == "ft":
                v = ft[ft.protocol == pr].acc
                if not len(v):
                    continue
                m, e = v.mean(), v.std()
            else:
                r = sm[(sm.features == f) & (sm.clf == cl) & (sm.protocol == pr)].iloc[0]; m, e = r["mean"], r["std"]
            d.errorbar(m, yy + 0.25 - 0.25 * k, xerr=e, fmt=mk, color=col, mfc=mf, ms=3.6, elinewidth=0.9, capsize=1.5, capthick=0.7)
        d.plot([], [], mk, color=col, mfc=mf, ms=3.6, label=lab)
    d.set_yticks(y); d.set_yticklabels([l for *_, l in order]); d.set_xlim(0.755, 1.008); d.set_ylim(-0.6, 9.6); d.grid(axis="x"); d.set_xlabel("Accuracy on LC25000 colon")
    d.legend(loc="upper left", borderaxespad=0.3, handletextpad=0.3); letter(fig, 0.5, 82, "d")
    save(fig, "FigS1", photo=True)


def figS3():
    lc = pd.read_csv("results/nct_learning_curve.csv"); lc["n"] = lc.n_per_class.replace("all", 1500).astype(int)
    H = 70
    fig = figure(H)
    for k, b in enumerate(("vit_in21k", "phikon", "phikon2")):
        a = axes(fig, 14 + 54.5 * k, 19, 48, 44)
        for m, c, mk, mf, ls, lab in ((f"deep:{b}", BLUE, "D", BLUE, "-", "Embedding alone"), (f"late:{b}+hand", GREEN, "o", "white", "--", "Late fusion"),
                                      ("hand", ORANGE, "o", ORANGE, "-", "All handcrafted (72)"), ("topo", ORANGE, "^", "white", "--", "Topology (64)")):
            s = lc[lc.model == m].groupby("n").bacc.agg(["mean", "std"])
            a.errorbar(s.index, s["mean"], s["std"].fillna(0), color=c, marker=mk, mfc=mf, ms=3.6, lw=1.1, ls=ls, elinewidth=0.8, capsize=1.4, capthick=0.7, label=lab)
        a.set_xscale("log"); a.set_xticks([10, 100, 1000]); a.set_xticklabels(["10", "100", "1,000"]); a.minorticks_off(); a.set_ylim(0.2, 1.0); a.grid(axis="y")
        a.set_xlabel("Training tiles per class")
        if k == 0:
            a.set_ylabel("Balanced accuracy, external"); h, l = a.get_legend_handles_labels()
        else:
            a.set_yticklabels([])
        letter(fig, 0.5 if k == 0 else 11 + 54.5 * k, H - 0.5, "abc"[k])
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0), ncol=4, handlelength=2.4, columnspacing=1.8, borderaxespad=0.3)
    save(fig, "FigS3")


def figS4():
    sys.path.insert(0, "code")
    from common import load_hand, HAND, labels_from_paths
    allp = pd.read_csv("results/nct_perm_importance.csv"); pi = allp.head(15)[::-1]
    grp = lambda n: "morph" if n.startswith("nuc_") else "spectral" if n.startswith(("spec_", "heat_")) or n == "knn_clust" else "ph" if n.startswith(("h0_", "h1_", "betti1_")) else "graph"
    col = {"morph": (GRAY, ""), "graph": (BLUE, "////"), "spectral": (GREEN, "...."), "ph": (ORANGE, "xxxx")}
    lab = {"morph": "Nuclear morphology", "graph": "Graph statistics", "spectral": "Laplacian spectrum", "ph": "Persistent homology"}
    X, names = load_hand("features/val_graph", HAND); y = labels_from_paths(val_tiles()[0])
    H = 82
    fig = figure(H)
    a = axes(fig, 30, 12, 42, 63)
    plt.rcParams["hatch.linewidth"] = 0.5
    for i, r in enumerate(pi.itertuples()):
        c, h = col[grp(r.feature)]
        a.barh(i, r.importance, 0.7, xerr=r.std, color="white" if h else c, edgecolor=c, hatch=h, linewidth=0.8, error_kw=dict(lw=0.8, capsize=1.4, capthick=0.7, ecolor=INK))
    a.set_yticks(range(15)); a.set_yticklabels(pi.feature); a.set_xlabel("Decrease in balanced accuracy"); a.set_ylim(-0.6, 14.6)
    a.legend(handles=[Patch(facecolor="white" if col[k][1] else col[k][0], edgecolor=col[k][0], hatch=col[k][1], label=lab[k]) for k in lab], loc="lower right", borderaxespad=0.1, handlelength=1.4, labelspacing=0.3)
    letter(fig, 0.5, H - 0.5, "a")
    top = [n for n in allp.feature if grp(n) != "morph"][:2]
    for k, (f, yl) in enumerate(zip(top, ("Total $H_0$ persistence (µm)", "Skewness of Delaunay edge lengths"))):
        a = axes(fig, 89 + 47 * k, 12, 36, 63); v = X[:, names.index(f)]
        bp = a.boxplot([v[y == c] for c in range(9)], showfliers=False, widths=0.6, patch_artist=True, medianprops=dict(color=INK, lw=1.2), boxprops=dict(facecolor="#dbe7f8", edgecolor=BLUE, lw=0.8), whiskerprops=dict(color=BLUE, lw=0.8), capprops=dict(color=BLUE, lw=0.8))
        a.set_xticks(range(1, 10)); a.set_xticklabels(CLASSES, rotation=90); a.set_ylabel(yl, labelpad=2); a.grid(axis="y"); letter(fig, 75.5 + 48 * k, H - 0.5, "bc"[k])
    print("top topology descriptors", top)
    save(fig, "FigS4")


def figS5():
    q = pd.read_csv("results/quantum_ablation.csv"); main = q[~q.model.str.startswith("VQC noisy")]
    s = main.groupby("model").auc.agg(["mean", "std"]).sort_values("mean")
    nice = {"VQC (8 qubits, L=3)": "Variational quantum classifier", "MLP 8-8-1": "Multilayer perceptron", "RBF-SVM": "RBF support vector machine",
            "Logistic regression": "Logistic regression", "Gradient boosting (8 PCA)": "Boosting, 8 components", "Gradient boosting (all topology)": "Boosting, all 64 descriptors"}
    H = 60
    fig = figure(H)
    a = axes(fig, 46, 12, 48, 42)
    for i, (m, r) in enumerate(s.iterrows()):
        c = PURPLE if "VQC" in m else INK
        a.errorbar(r["mean"], i, xerr=r["std"], fmt="o" if "VQC" in m else "s", color=c, ms=4.4, elinewidth=1, capsize=1.8, capthick=0.8)
    a.set_yticks(range(len(s))); a.set_yticklabels([nice.get(m, m) for m in s.index]); a.set_xlim(0.64, 0.80); a.set_ylim(-0.6, len(s) - 0.4); a.grid(axis="x"); a.set_xlabel("AUC, tumor against normal mucosa"); letter(fig, 0.5, H - 0.5, "a")
    nz = q[q.model.str.startswith("VQC noisy")].copy(); nz["p"] = nz.model.str.extract(r"p=([\d.]+)").astype(float); t = nz.groupby("p").auc.agg(["mean", "std"])
    b = axes(fig, 118, 12, 52, 42)
    b.errorbar(range(len(t)), t["mean"], t["std"], color=PURPLE, marker="o", ms=4.4, lw=1.2, elinewidth=0.9, capsize=1.8, capthick=0.8)
    b.set_xticks(range(len(t))); b.set_xticklabels([f"{p:g}" for p in t.index]); b.set_xlim(-0.4, len(t) - 0.6); b.set_ylim(0.70, 0.85); b.grid(axis="y"); b.set_xlabel("Depolarizing probability per qubit and layer"); b.set_ylabel("AUC, 400-tile subset"); letter(fig, 102, H - 0.5, "b")
    print(t); save(fig, "FigS5")


if __name__ == "__main__":
    for f in sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig7"]:
        globals()[f]()
