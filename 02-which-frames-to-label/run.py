"""Compare frame-selection strategies at tiny labelling budgets.

Starting point: a base model from project 1 that has never seen speakers F5 and M5.
Unlabelled pool: all of F5's and M5's videos 1-11. For each strategy and budget k, we pick k
frames, "ask the expert" (reveal their masks), fine-tune, and test on videos 13-15.
Results are appended as they finish; restarting skips finished runs.

    python run.py                          # weakest base model (most room to improve)
    python run.py --base F1234M1234_8      # strongest base model: does choosing still matter?
"""
import argparse
import json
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
from strategies import STRATEGIES  # noqa: E402

BASE_CKPTS = out_dir(HERE.parent / "01-few-shot-vocal-tract-segmentation", "checkpoints")
SPEAKERS, POOL, VAL, TEST = ["F5", "M5"], range(1, 12), [12], [13, 14, 15]
RESULTS = out_dir(HERE, "results")


@torch.no_grad()
def describe_pool(model, frames, batch=256):
    """Encoder embedding and mean per-pixel prediction entropy for every pool frame."""
    model.eval()
    embs, ents = [], []
    for i in range(0, len(frames), batch):
        x = torch.as_tensor(frames[i:i + batch], device=device())
        p = torch.sigmoid(model(x)).clamp(1e-6, 1 - 1e-6)
        ents.append((-(p * p.log() + (1 - p) * (1 - p).log())).mean(dim=(1, 2, 3)).cpu().numpy())
        embs.append(model.embed(x).cpu().numpy())
    return np.concatenate(embs), np.concatenate(ents)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="F1M1_2")
    p.add_argument("--budgets", nargs="+", type=int, default=[1, 2, 3, 5, 10])
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--width", type=int, default=32)
    args = p.parse_args()

    ckpt = BASE_CKPTS / f"{args.base}.pt"
    if not ckpt.exists():
        sys.exit(f"{ckpt} not found. Run project 1's pretrain.py first.")

    def fresh_model():
        m = UNet(width=args.width).to(device())
        m.load_state_dict(torch.load(ckpt, map_location=device()))
        return m

    pool_x, pool_y, pool_index = usc_timit.load(SPEAKERS, POOL)
    val = usc_timit.load(SPEAKERS, VAL)[:2]
    test = usc_timit.load(SPEAKERS, TEST)[:2]
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"selection_{args.base}.csv"

    # 1) every strategy picks its frames (cheap, no training), saved for the figures
    emb, entropy = describe_pool(fresh_model(), pool_x)
    np.savez(RESULTS / f"pool_{args.base}.npz", emb=emb, entropy=entropy, index=np.array(pool_index, dtype=object))
    order = np.arange(len(pool_x))  # pool is already in recording order
    picks = {name: {str(k): {str(r): np.asarray(fn(k, emb=emb, entropy=entropy, order=order,
                                                  rng=np.random.default_rng(r))).tolist()
                             for r in range(args.rounds)} for k in args.budgets}
             for name, fn in STRATEGIES.items()}
    (RESULTS / f"picks_{args.base}.json").write_text(json.dumps({"base": args.base, "picks": picks}))

    # 2) fine-tune on each set of picks and test
    done = set(map(tuple, pd.read_csv(out)[["strategy", "budget", "round"]].values)) if out.exists() else set()
    if not done:
        zero = evaluate(fresh_model(), *test)
        pd.DataFrame([{"strategy": s, "budget": 0, "round": 0, **zero} for s in STRATEGIES]).to_csv(out, index=False)
    for name in STRATEGIES:
        for k in args.budgets:
            for r in range(args.rounds):
                if (name, k, r) in done:
                    continue
                idx = np.array(picks[name][str(k)][str(r)])
                model, _ = fit(fresh_model(), (pool_x[idx], pool_y[idx]), val, epochs=args.epochs, patience=5,
                               lr=1e-4, batch=8, seed=r, min_samples=160)
                row = {"strategy": name, "budget": k, "round": r, **evaluate(model, *test)}
                pd.DataFrame([row]).to_csv(out, mode="a", header=False, index=False)
            d = pd.read_csv(out).query("strategy == @name and budget == @k").dice_mean
            print(f"{name:>26}  k={k:2d}  Dice={d.mean():.4f} ± {d.std(ddof=0):.4f}", flush=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
