"""Step 2: adapt every base model to the unseen speakers F5 and M5 with k labelled frames.

For each base model and each k in {0, 1, 5, 10, 15}, we draw k random frames from video 11
of F5 and M5, fine-tune, and test on videos 13-15. Each k is repeated with several random
draws, because with very few frames *which* frames you get matters a lot.
Every finished run is appended to results/finetune.csv immediately; restarting skips finished runs.

    python finetune.py                    # all base models, 10 rounds (as in the paper)
    python finetune.py --rounds 3         # faster
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rtmri import out_dir, usc_timit  # noqa: E402
from rtmri.training import device, evaluate, fit  # noqa: E402
from rtmri.unet import UNet  # noqa: E402

FRAME_COUNTS = [0, 1, 5, 10, 15]
SPEAKERS, POOL_VIDEO, VAL_VIDEO, TEST_VIDEOS = ["F5", "M5"], [11], [12], [13, 14, 15]
SHOWCASE = ("F1234M1234_8", 15)  # this (base, k) run's model is kept for the figures
CKPT, RESULTS = out_dir(HERE, "checkpoints"), out_dir(HERE, "results")
OUT = RESULTS / "finetune.csv"


def load_base(name, width):
    model = UNet(width=width).to(device())
    model.load_state_dict(torch.load(CKPT / f"{name}.pt", map_location=device()))
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bases", nargs="+", default=None, help="base model names (default: every checkpoint except 'matched')")
    p.add_argument("--frames", nargs="+", type=int, default=FRAME_COUNTS)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4, help="lower than pretraining so we adapt, not overwrite")
    args = p.parse_args()

    bases = args.bases or sorted(c.stem for c in CKPT.glob("*.pt") if c.stem not in ("matched", "showcase"))
    if not bases:
        sys.exit("No base models found. Run pretrain.py first.")
    pool = usc_timit.load(SPEAKERS, POOL_VIDEO)[:2]
    val = usc_timit.load(SPEAKERS, VAL_VIDEO)[:2]
    test = usc_timit.load(SPEAKERS, TEST_VIDEOS)[:2]
    RESULTS.mkdir(exist_ok=True)
    done = set(map(tuple, pd.read_csv(OUT)[["base", "frames", "round"]].values)) if OUT.exists() else set()

    for base in bases:
        for k in args.frames:
            for r in range(args.rounds if k > 0 else 1):  # k = 0 is deterministic: just test the base model
                if (base, k, r) in done:
                    continue
                model = load_base(base, args.width)
                if k > 0:
                    pick = np.random.default_rng(r).choice(len(pool[0]), size=k, replace=False)
                    # each epoch = 20 steps of batch 8, however few frames there are
                    model, _ = fit(model, (pool[0][pick], pool[1][pick]), val, epochs=args.epochs, patience=5,
                                   lr=args.lr, batch=8, seed=r, min_samples=160)
                row = {"base": base, "frames": k, "round": r, **evaluate(model, *test)}
                pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
                if (base, k) == SHOWCASE and r == 0:
                    torch.save(model.state_dict(), CKPT / "showcase.pt")
            d = pd.read_csv(OUT).query("base == @base and frames == @k").dice_mean
            print(f"{base:>16}  k={k:2d}  Dice={d.mean():.3f} ± {d.std(ddof=0):.3f}", flush=True)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
