"""Step 1: train the base models (and the 'matched condition' upper bound).

Base models see 1-4 speaker pairs with 2, 4 or 8 videos each (12 models). The matched model
is trained directly on the test speakers (F5, M5) and sets the bar every other model is compared to.
Models whose checkpoint already exists are skipped, so an interrupted run can simply be restarted.

    python pretrain.py                            # all 12 base models + matched model
    python pretrain.py --groups F1M1 --videos 2   # a quick single run
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rtmri import out_dir, usc_timit  # noqa: E402
from rtmri.training import device, evaluate, fit  # noqa: E402
from rtmri.unet import UNet  # noqa: E402

GROUPS = {
    "F1M1": ["F1", "M1"],
    "F12M12": ["F1", "F2", "M1", "M2"],
    "F123M123": ["F1", "F2", "F3", "M1", "M2", "M3"],
    "F1234M1234": ["F1", "F2", "F3", "F4", "M1", "M2", "M3", "M4"],
}
SPLITS = {2: 1, 4: 1, 8: 2}          # training videos -> validation videos (paper: 2:1, 4:1, 8:2)
TEST_SPEAKERS, TEST_VIDEOS = ["F5", "M5"], [13, 14, 15]
CKPT, RESULTS = out_dir(HERE, "checkpoints"), out_dir(HERE, "results")


def train_one(name, speakers, n_train, n_val, args):
    train = usc_timit.load(speakers, range(1, n_train + 1))[:2]
    val = usc_timit.load(speakers, range(n_train + 1, n_train + n_val + 1))[:2]
    model = UNet(width=args.width).to(device())
    # every epoch sees >= 2048 samples, so the 2-video models get as many updates as the 8-video ones
    model, val_dice = fit(model, train, val, epochs=args.epochs, patience=args.patience, seed=args.seed,
                          min_samples=2048)
    torch.save(model.state_dict(), CKPT / f"{name}.pt")
    test = usc_timit.load(TEST_SPEAKERS, TEST_VIDEOS)[:2]
    row = {"model": name, "train_frames": len(train[0]), "val_dice": val_dice, **evaluate(model, *test)}
    print(f"{name:>16}  frames={row['train_frames']:5d}  test Dice={row['dice_mean']:.3f}", flush=True)
    return row


def save(row):
    out = RESULTS / "base_models.csv"
    df = pd.DataFrame([row])
    if out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[old.model != row["model"]], df])
    df.to_csv(out, index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--groups", nargs="+", default=list(GROUPS), choices=list(GROUPS))
    p.add_argument("--videos", nargs="+", type=int, default=list(SPLITS), choices=list(SPLITS))
    p.add_argument("--no-matched", action="store_true", help="skip the matched-condition model")
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true", help="retrain even if the checkpoint exists")
    args = p.parse_args()
    CKPT.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    jobs = [(f"{g}_{n}", GROUPS[g], n, SPLITS[n]) for g in args.groups for n in args.videos]
    if not args.no_matched:  # upper bound: trained on the test speakers' own videos 1-8, validated on 9-10
        jobs.append(("matched", TEST_SPEAKERS, 8, 2))
    for name, speakers, n_train, n_val in jobs:
        if (CKPT / f"{name}.pt").exists() and not args.force:
            print(f"{name:>16}  already trained, skipping")
            continue
        save(train_one(name, speakers, n_train, n_val, args))
    print(f"saved {RESULTS / 'base_models.csv'}")


if __name__ == "__main__":
    main()
