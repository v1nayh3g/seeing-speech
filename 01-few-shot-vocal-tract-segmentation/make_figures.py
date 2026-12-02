"""Step 3: turn results/*.csv and the showcase model into the figures used in the README.

    python make_figures.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rtmri import out_dir, usc_timit  # noqa: E402
from rtmri.training import device, predict  # noqa: E402
from rtmri.unet import UNet  # noqa: E402
from rtmri.viz import MASK_COLORS, OKABE_ITO, label, outline, save_gif, use_style  # noqa: E402

FIG, RES, CKPT = out_dir(HERE, "figures"), out_dir(HERE, "results"), out_dir(HERE, "checkpoints")
GROUP_LABELS = {"F1M1": "1 speaker pair", "F12M12": "2 speaker pairs",
                "F123M123": "3 speaker pairs", "F1234M1234": "4 speaker pairs"}


def hero_gif():
    """Side-by-side: expert annotation vs. the model adapted with 15 frames, on an unseen test video."""
    model = UNet().to(device())
    model.load_state_dict(torch.load(CKPT / "showcase.pt", map_location=device()))
    frames, masks = usc_timit.load_video("F5", 13)
    preds = predict(model, frames)
    out = []
    for f, m, p in zip(frames[:, 0], masks, preds):
        left = label(outline(f, m), "Expert annotation")
        right = label(outline(f, p), "Model (15 labelled frames)")
        out.append(np.concatenate([left, np.zeros((left.shape[0], 6, 3), np.uint8), right], axis=1))
    save_gif(out, FIG / "hero.gif", fps=10)


def frames_vs_dice(ft, base):
    """How fast each pretraining set closes the gap to the matched model, with ±1 SD over random frame draws."""
    fig, ax = plt.subplots(figsize=(6.4, 4))
    markers = ["o", "s", "^", "D"]
    colors = [OKABE_ITO[i] for i in (0, 1, 2, 4)]  # skip the pale yellow: too faint on white
    for (g, name), c, mk in zip(GROUP_LABELS.items(), colors, markers):
        d = ft[ft.base == f"{g}_8"].groupby("frames").dice_mean.agg(["mean", "std"]).fillna(0)
        if d.empty:
            continue
        ax.plot(d.index, d["mean"], marker=mk, color=c, lw=2, label=f"pretrained on {name}")
        ax.fill_between(d.index, d["mean"] - d["std"], d["mean"] + d["std"], color=c, alpha=0.15, lw=0)
    if "matched" in set(base.model):
        m = base.loc[base.model == "matched", "dice_mean"].item()
        ax.axhline(m, color="0.3", ls="--", lw=1.2, label="trained on the new speakers' own videos")
    ax.legend(loc="lower right", fontsize=8)
    ax.set(xlabel="Labelled frames from the new speakers", ylabel="Test Dice (mean of 3 masks)",
           title="A handful of labelled frames closes the gap", xticks=sorted(ft.frames.unique()))
    ax.text(1.0, -0.2, "Base models pretrained on 8 videos per speaker. Shaded: ±1 SD over random frame draws.",
            transform=ax.transAxes, ha="right", fontsize=7, color="0.4")
    fig.savefig(FIG / "frames_vs_dice.png")
    plt.close(fig)


def budget_heatmap(ft):
    """Both knobs of the paper at once: pretraining data (rows) vs. adaptation frames (columns)."""
    t = ft.groupby(["base", "frames"]).dice_mean.mean().unstack()
    order = [f"{g}_{v}" for g in GROUP_LABELS for v in (2, 4, 8) if f"{g}_{v}" in t.index]
    t = t.loc[order]
    fig, ax = plt.subplots(figsize=(5.6, 0.38 * len(t) + 1.4))
    im = ax.imshow(t.values, cmap="cividis", aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                    color="black" if v > np.nanmean(t.values) else "white")
    ax.set_xticks(range(t.shape[1]), t.columns)
    ax.set_yticks(range(t.shape[0]), [f"{GROUP_LABELS[n.split('_')[0]]}, {n.split('_')[1]} videos" for n in t.index])
    ax.set(xlabel="Labelled frames from the new speakers", title="Pretraining data vs. adaptation data")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Test Dice (mean over rounds)", shrink=0.8)
    fig.savefig(FIG / "data_budget_heatmap.png")
    plt.close(fig)


def per_mask(ft):
    """The tongue mask (C2) moves the most and is the hardest to segment."""
    d = ft[ft.base == "F1234M1234_8"]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for k, (name, c, mk) in enumerate(zip(usc_timit.MASK_NAMES, MASK_COLORS, ["o", "s", "^"])):
        s = d.groupby("frames")[f"dice_mask{k + 1}"].agg(["mean", "std"]).fillna(0)
        ax.errorbar(s.index + (k - 1) * 0.25, s["mean"], yerr=s["std"], marker=mk, color=c, capsize=3, lw=2, label=name)
    ax.set(xlabel="Labelled frames from the new speakers", ylabel="Test Dice",
           title="Which part of the vocal tract is hardest?", xticks=sorted(d.frames.unique()))
    ax.legend(loc="lower right")
    fig.savefig(FIG / "per_mask.png")
    plt.close(fig)


def main():
    use_style()
    FIG.mkdir(exist_ok=True)
    ft, base = pd.read_csv(RES / "finetune.csv"), pd.read_csv(RES / "base_models.csv")
    frames_vs_dice(ft, base)
    budget_heatmap(ft)
    per_mask(ft)
    if (CKPT / "showcase.pt").exists():
        hero_gif()
    print(f"figures written to {FIG}")


if __name__ == "__main__":
    main()
