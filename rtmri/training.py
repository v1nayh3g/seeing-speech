"""Training, evaluation and metrics shared by the segmentation projects."""
import copy
import random

import numpy as np
import torch
import torch.nn.functional as F


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def soft_dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(2, 3))
    union = p.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    return 1 - ((2 * inter + eps) / (union + eps)).mean()


def loss_fn(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target) + soft_dice_loss(logits, target)


@torch.no_grad()
def predict(model, frames, batch=256):
    """Return predicted masks (N, 3, H, W) as 0/1 numpy arrays."""
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(frames), batch):
        x = torch.as_tensor(frames[i:i + batch], device=dev)
        out.append((torch.sigmoid(model(x)) > 0.5).float().cpu().numpy())
    return np.concatenate(out)


def metrics(pred, target):
    """Per-mask Dice and pixel accuracy, averaged over frames. Returns a flat dict."""
    inter = (pred * target).sum(axis=(2, 3))
    denom = pred.sum(axis=(2, 3)) + target.sum(axis=(2, 3))
    dice = np.where(denom > 0, 2 * inter / np.maximum(denom, 1e-8), 1.0).mean(axis=0)
    acc = (pred == target).mean(axis=(0, 2, 3))
    out = {f"dice_mask{k + 1}": float(dice[k]) for k in range(3)}
    out.update({f"acc_mask{k + 1}": float(acc[k]) for k in range(3)})
    out["dice_mean"], out["acc_mean"] = float(dice.mean()), float(acc.mean())
    return out


def evaluate(model, frames, masks):
    return metrics(predict(model, frames), masks)


def fit(model, train, val, epochs=30, patience=5, lr=1e-3, batch=32, seed=0, augment=True, min_samples=0):
    """Train with early stopping on validation Dice; returns the best model (in place) and its val Dice.

    min_samples: an "epoch" shows at least this many (repeated) samples. Without it, fine-tuning on
    1 frame would mean 1 gradient step per epoch, and small training sets would barely train.
    """
    seed_everything(seed)
    dev = next(model.parameters()).device
    x_tr = torch.as_tensor(train[0], device=dev)
    y_tr = torch.as_tensor(train[1], device=dev)
    reps = max(1, -(-min_samples // len(x_tr)))  # ceil division
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, wait = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x_tr) * reps, device=dev) % len(x_tr)
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            x, y = x_tr[idx], y_tr[idx]
            if augment:  # small brightness/contrast jitter; no flips (anatomy has a fixed orientation)
                g = 1 + 0.2 * (torch.rand(len(x), 1, 1, 1, device=dev) - 0.5)
                b = 0.1 * (torch.rand(len(x), 1, 1, 1, device=dev) - 0.5)
                x = (x * g + b).clamp(0, 1)
            if len(x) == 1:  # BatchNorm needs >1 sample in train mode
                x, y = x.repeat(2, 1, 1, 1), y.repeat(2, 1, 1, 1)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
        score = evaluate(model, *val)["dice_mean"]
        if score > best:
            best, best_state, wait = score, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, best
