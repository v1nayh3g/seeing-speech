"""Classify which of 18 VCV utterances someone said, from MRI alone, for speakers the model has never seen.

5-fold cross-validation grouped by speaker: no speaker appears in both training and test.

Repeated with 3 seeds (different weight init and inner split) so the spread is honest.

    python train.py --input video
    python train.py --input shape
    python train.py --input fusion
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rtmri import out_dir  # noqa: E402
from rtmri.training import device, seed_everything  # noqa: E402
from data import CLASSES, load  # noqa: E402
from models import Reader  # noqa: E402

RESULTS = out_dir(HERE, "results")


def batches(idx, d, batch, shuffle, rng=None, augment=False):
    idx = rng.permutation(idx) if shuffle else idx
    for i in range(0, len(idx), batch):
        j = idx[i:i + batch]
        v = torch.as_tensor(d["video"][j], device=device())
        s = torch.as_tensor(d["shape"][j], device=device())
        if augment:  # brightness/contrast jitter on video, tiny jitter on coordinates
            v = (v * torch.empty(len(j), 1, 1, 1, 1, device=v.device).uniform_(0.8, 1.2)
                 + torch.empty(len(j), 1, 1, 1, 1, device=v.device).uniform_(-0.1, 0.1)).clamp(0, 1)
            s = s + 0.05 * torch.randn_like(s)
        yield v, s, torch.as_tensor(d["label"][j], device=device())


@torch.no_grad()
def predict(model, idx, d):
    model.eval()
    return np.concatenate([model(v, s).argmax(1).cpu().numpy() for v, s, _ in batches(idx, d, 128, False)])


def train_fold(d, tr, va, args, seed):
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = Reader(args.input, n_shape=d["shape"].shape[-1]).to(device())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    best, best_state, wait = -1, None, 0
    for _ in range(args.epochs):
        model.train()
        for v, s, y in batches(tr, d, args.batch, True, rng, augment=True):
            opt.zero_grad()
            F.cross_entropy(model(v, s), y, label_smoothing=0.1).backward()
            opt.step()
        acc = (predict(model, va, d) == d["label"][va]).mean()
        if acc > best:
            best, best_state, wait = acc, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= args.patience:
                break
    model.load_state_dict(best_state)
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", choices=["video", "shape", "fusion"], required=True)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = p.parse_args()

    d = load()
    # standardise coordinates once, using statistics that don't depend on labels
    d["shape"] = (d["shape"] - d["shape"].mean((0, 1))) / (d["shape"].std((0, 1)) + 1e-6)
    rows = []
    for seed in args.seeds:
        for fold, (train_all, test) in enumerate(GroupKFold(args.folds).split(d["label"], groups=d["subject"])):
            inner = GroupShuffleSplit(1, test_size=0.15, random_state=100 * seed + fold)
            tr, va = next(inner.split(train_all, groups=d["subject"][train_all]))
            model = train_fold(d, train_all[tr], train_all[va], args, seed=100 * seed + fold)
            pred = predict(model, test, d)
            print(f"seed {seed} fold {fold}: accuracy {(pred == d['label'][test]).mean():.3f}", flush=True)
            rows += [{"input": args.input, "seed": seed, "fold": fold, "subject": d["subject"][i],
                      "true": CLASSES[d["label"][i]], "pred": CLASSES[p_]} for i, p_ in zip(test, pred)]

    RESULTS.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"predictions_{args.input}.csv", index=False)
    acc = df.assign(ok=df.true == df.pred).groupby(["seed", "fold"]).ok.mean()
    print(f"{args.input}: {acc.mean():.3f} ± {acc.std():.3f} over {len(acc)} runs "
          f"({args.folds} speaker-disjoint folds x {len(args.seeds)} seeds; chance {1 / 18:.3f})")


if __name__ == "__main__":
    main()
