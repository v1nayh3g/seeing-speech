"""Turn results/ into README figures: a map of every frame, the budget curves, and the frames each strategy picked.

    python make_figures.py                       # base model F1M1_2
    python make_figures.py --base F1234M1234_8   # figures get a _F1234M1234_8 suffix
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rtmri import out_dir, usc_timit  # noqa: E402
from rtmri.viz import OKABE_ITO, use_style  # noqa: E402

RES, FIG = out_dir(HERE, "results"), out_dir(HERE, "figures")
STYLE = {  # one colour + one marker per strategy, so it reads in greyscale too
    "Random": (OKABE_ITO[7], "o"),
    "Evenly spaced": (OKABE_ITO[2], "s"),
    "Most uncertain": (OKABE_ITO[5], "^"),
    "Most diverse (core-set)": (OKABE_ITO[4], "D"),
    "Most typical (TypiClust)": (OKABE_ITO[0], "h"),
}
SHOW_BUDGET = "5"
SUFFIX = ""  # set in main() for non-default base models


def frame_map(emb, index, picks):
    """Every unlabelled frame as a dot (similar frames sit close together); each panel shows one strategy's 5 picks."""
    xy = TSNE(n_components=2, perplexity=30, random_state=0, init="pca").fit_transform(
        PCA(n_components=min(30, emb.shape[1]), random_state=0).fit_transform(emb))
    speaker = np.array([s for s, _, _ in index])
    fig, axes = plt.subplots(1, len(STYLE), figsize=(3.1 * len(STYLE), 3.4), sharex=True, sharey=True)
    for ax, (name, (c, mk)) in zip(axes, STYLE.items()):
        for spk, shade in (("F5", "0.80"), ("M5", "0.62")):
            ax.scatter(*xy[speaker == spk].T, s=4, color=shade, lw=0, label=spk)
        chosen = picks[name][SHOW_BUDGET]["0"]
        ax.scatter(*xy[chosen].T, s=140, color=c, marker=mk, edgecolor="white", lw=1.2, zorder=3)
        for n, (x, y) in enumerate(xy[chosen], 1):
            ax.text(x, y, str(n), ha="center", va="center", fontsize=7, color="white", fontweight="bold", zorder=4)
        ax.set_title(name, fontsize=9)
        ax.set(xticks=[], yticks=[])
        ax.grid(False)
    axes[0].legend(loc="lower left", fontsize=7, markerscale=3, title="pool frames", title_fontsize=7)
    fig.suptitle(f"Where each strategy spends a budget of {SHOW_BUDGET} labels (t-SNE of encoder features)", fontweight="bold")
    fig.savefig(FIG / f"frame_map{SUFFIX}.png")
    plt.close(fig)


def budget_curves(df):
    """Left: test Dice vs budget (±1 SD over rounds). Right: the same, minus random selection."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    rand = df[df.strategy == "Random"].groupby("budget").dice_mean.mean()
    for name, (c, mk) in STYLE.items():
        s = df[df.strategy == name].groupby("budget").dice_mean.agg(["mean", "std"]).fillna(0)
        a.plot(s.index, s["mean"], marker=mk, color=c, lw=2, label=name)
        a.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], color=c, alpha=0.12, lw=0)
        b.plot(s.index, s["mean"] - rand.reindex(s.index), marker=mk, color=c, lw=2)
    a.set(xlabel="Frames labelled", ylabel="Test Dice", title="More labels help; but does choosing help?")
    b.axhline(0, color="0.3", lw=1)
    b.set(xlabel="Frames labelled", ylabel="Dice minus random selection", title="Gain over picking at random")
    a.legend(fontsize=8)
    n = df[df.budget > 0]["round"].nunique()
    fig.text(0.99, -0.02, f"Speakers F5 and M5, test videos 13-15. Shaded: ±1 SD over {n} rounds "
             "(same rounds for every strategy, so the gains are paired).", ha="right", fontsize=7, color="0.4")
    fig.savefig(FIG / f"budget_curves{SUFFIX}.png")
    plt.close(fig)


def picked_frames(index, picks):
    """The actual MRI frames each strategy asked the expert to label."""
    k = int(SHOW_BUDGET)
    fig, axes = plt.subplots(len(STYLE), k, figsize=(1.4 * k + 1.6, 1.45 * len(STYLE)), squeeze=False)
    for row, (name, (c, _)) in zip(axes, STYLE.items()):
        for ax, i in zip(row, picks[name][SHOW_BUDGET]["0"]):
            spk, pos, f = index[i]
            ax.imshow(usc_timit.load_video(spk, int(pos))[0][f, 0], cmap="gray")
            ax.set_xlabel(f"{spk} v{pos} #{f}", fontsize=6)
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(c)
                sp.set_linewidth(2.5)
        row[0].set_ylabel(name.replace(" (", "\n("), fontsize=8, rotation=0, ha="right", va="center")
    fig.suptitle(f"The {k} frames each strategy chose", fontweight="bold")
    fig.savefig(FIG / f"picked_frames{SUFFIX}.png")
    plt.close(fig)


def main():
    global SUFFIX, SHOW_BUDGET
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="F1M1_2")
    base = p.parse_args().base
    SUFFIX = "" if base == "F1M1_2" else f"_{base}"
    use_style()
    FIG.mkdir(exist_ok=True)
    pool = np.load(RES / f"pool_{base}.npz", allow_pickle=True)
    picks = json.loads((RES / f"picks_{base}.json").read_text())["picks"]
    budgets = next(iter(picks.values())).keys()
    SHOW_BUDGET = SHOW_BUDGET if SHOW_BUDGET in budgets else max(budgets, key=int)
    index = [tuple(x) for x in pool["index"]]
    budget_curves(pd.read_csv(RES / f"selection_{base}.csv"))
    frame_map(pool["emb"], index, picks)
    picked_frames(index, picks)
    print(f"figures written to {FIG}")


if __name__ == "__main__":
    main()
