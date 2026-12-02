"""Figures for the README: the vocal-tract alphabet GIF (data only), accuracy per input, and what gets confused.

    python make_figures.py          # the GIF needs only the data; the charts need results/predictions_*.csv
"""
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rtmri import out_dir  # noqa: E402
from rtmri.viz import MASK_COLORS, OKABE_ITO, hex_to_rgb, label, save_gif, use_style  # noqa: E402
from data import CLASSES, PLACE, VOICED, VOWEL, load  # noqa: E402

RES, FIG = out_dir(HERE, "results"), out_dir(HERE, "figures")
INPUTS = {"video": ("MRI video", OKABE_ITO[4], "o"),
          "shape": ("Expert contours", OKABE_ITO[0], "s"),
          "fusion": ("Video + contours", OKABE_ITO[2], "D")}


def alphabet_gif(d, scale=4):
    """Six consonants between two 'a's, one speaker, contours drawn over the MRI, all frames in sync."""
    words = ["ABA", "APA", "ADA", "ATA", "AGA", "AKA"]
    subjects = [s for s in np.unique(d["subject"])
                if all(((d["subject"] == s) & (d["label"] == CLASSES.index(w))).any() for w in words)]
    if not subjects:
        return
    s = subjects[0]
    clips = [np.flatnonzero((d["subject"] == s) & (d["label"] == CLASSES.index(w)))[0] for w in words]
    out = []
    for t in range(d["video"].shape[1]):
        tiles = []
        for w, i in zip(words, clips):
            f = (d["video"][i, t, 0] * 255).astype(np.uint8)
            img = cv2.cvtColor(cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2RGB)
            for c, col in zip(d["contours"][i, t], MASK_COLORS):
                if np.any(c):
                    cv2.polylines(img, [np.round(c * scale).astype(np.int32)], False, hex_to_rgb(col), 2, cv2.LINE_AA)
            tiles.append(label(img, f"a-{w[1].lower()}-a  ({PLACE[w]}, {'voiced' if VOICED[w] else 'voiceless'})", size=0.45))
        gap = np.zeros((tiles[0].shape[0], 4, 3), np.uint8)
        rows = [np.concatenate([tiles[k], gap, tiles[k + 1], gap, tiles[k + 2]], axis=1) for k in (0, 3)]
        out.append(np.concatenate([rows[0], np.zeros((4, rows[0].shape[1], 3), np.uint8), rows[1]], axis=0))
    save_gif(out + out[::-1], FIG / "vocal_tract_alphabet.gif", fps=4)  # play forward then back: smooth loop


def accuracy(preds):
    """Accuracy on unseen speakers for each input, every fold shown as a dot."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for x, (key, (name, c, mk)) in enumerate((k, v) for k, v in INPUTS.items() if k in preds):
        acc = preds[key].assign(ok=lambda df: df.true == df.pred).groupby(["seed", "fold"]).ok.mean()
        ax.scatter(np.full(len(acc), x) + np.linspace(-0.12, 0.12, len(acc)), acc, color=c, marker=mk, s=28, alpha=0.7)
        ax.errorbar(x + 0.3, acc.mean(), yerr=acc.std(), color=c, marker=mk, ms=9, capsize=4, lw=2)
        ax.annotate(f"{acc.mean():.0%}", (x + 0.3, acc.mean()), xytext=(9, 0), textcoords="offset points",
                    va="center", color=c, fontweight="bold")
    ax.axhline(1 / 18, color="0.4", ls="--", lw=1)
    ax.text(-0.4, 1 / 18 + 0.015, "chance (1 in 18)", color="0.4", fontsize=8)
    names = [v[0] for k, v in INPUTS.items() if k in preds]
    ax.set(xticks=range(len(names)), xticklabels=names, ylim=(0, 1), ylabel="Accuracy on unseen speakers",
           title="What does the model need to see?", xlim=(-0.5, len(names) - 0.2))
    ax.text(1, -0.18, "Dots: 15 runs (5 speaker-disjoint folds x 3 seeds). Bars: mean ± SD.", transform=ax.transAxes,
            ha="right", fontsize=7, color="0.4")
    fig.savefig(FIG / "accuracy.png")
    plt.close(fig)


def confusion_and_factors(preds):
    """Left: confusion matrix of the best input. Right: accuracy on each ingredient of the sound."""
    best = max(preds, key=lambda k: (preds[k].true == preds[k].pred).mean())
    df = preds[best]
    m = pd.crosstab(df.true, df.pred, normalize="index").reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    im = a.imshow(m.values, cmap="viridis", vmin=0, vmax=1)
    a.set_xticks(range(18), CLASSES, rotation=90, fontsize=7)
    a.set_yticks(range(18), CLASSES, fontsize=7)
    for k in (6, 12):  # vowel blocks
        a.axhline(k - 0.5, color="white", lw=1)
        a.axvline(k - 0.5, color="white", lw=1)
    a.set(xlabel="Predicted", ylabel="Said", title=f"Confusions ({INPUTS[best][0].lower()})")
    a.grid(False)
    fig.colorbar(im, ax=a, shrink=0.75, label="Fraction of clips")

    factors = {"Vowel\n(a / e / u)": (VOWEL, 1 / 3), "Place\n(lips / tip / back)": (PLACE, 1 / 3),
               "Voicing\n(b-p, d-t, g-k)": (VOICED, 1 / 2)}
    keys = [k for k in INPUTS if k in preds]
    w = 0.8 / len(keys)
    for j, key in enumerate(keys):
        name, c, _ = INPUTS[key]
        p = preds[key]
        vals = [(p.true.map(f) == p.pred.map(f)).mean() for f, _ in factors.values()]
        b.bar(np.arange(3) + (j - (len(keys) - 1) / 2) * w, vals, w, color=c, label=name)
    for i, (_, chance) in enumerate(factors.values()):
        b.hlines(chance, i - 0.45, i + 0.45, color="0.3", ls="--", lw=1)
    b.set_xticks(range(3), factors.keys())
    b.set(ylim=(0, 1), ylabel="Accuracy", title="Which part of the sound can the model read?")
    b.legend(fontsize=8, loc="lower left")
    b.text(1, -0.2, "Dashed: chance for each factor.", transform=b.transAxes, ha="right", fontsize=7, color="0.4")
    fig.savefig(FIG / "confusion_and_factors.png")
    plt.close(fig)


def main():
    use_style()
    FIG.mkdir(exist_ok=True)
    alphabet_gif(load())
    preds = {k: pd.read_csv(RES / f"predictions_{k}.csv") for k in INPUTS if (RES / f"predictions_{k}.csv").exists()}
    if preds:
        accuracy(preds)
        confusion_and_factors(preds)
    print(f"figures written to {FIG}")


if __name__ == "__main__":
    main()
