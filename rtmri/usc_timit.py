"""Load USC-TIMIT rtMRI frames and their three air-tissue boundary masks.

Layout on disk (see data/README.md):
    data/usc_timit/PNG_Frames/<subject>/<video>/<n>.png           68x68 frames
    data/usc_timit/PNG_Masks/<subject>/<video>/mask{1,2,3}/<n>.png 0 = air, 255 = tissue

Each subject has 15 annotated videos. We use them in the same order as the ICASSP paper:
positions 1-10 train/validate base models, 11 is the adaptation pool, 12 validates
fine-tuning, and 13-15 are the held-out test videos.
"""
from functools import lru_cache

import numpy as np
from PIL import Image

from . import DATA_DIR

ROOT = DATA_DIR / "usc_timit"
VIDEO_ORDER = [342, 391, 392, 393, 394, 395, 397, 398, 399, 406, 1, 2, 3, 4, 5]
SUBJECTS = ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"]
SIZE = 64  # frames are resized from 68x68 to 64x64 so the U-Net can halve them cleanly
MASK_NAMES = ["Upper contour (C1)", "Tongue & lower contour (C2)", "Back wall (C3)"]


def video_id(position: int) -> int:
    """Map a 1-based position (as used in the paper) to the folder name on disk."""
    return VIDEO_ORDER[position - 1]


def _frame_numbers(folder):
    return sorted(int(p.stem) for p in folder.glob("*.png"))


def _load_png(path, size=SIZE, mask=False):
    img = Image.open(path).convert("L").resize((size, size), Image.NEAREST if mask else Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return (arr > 0.5).astype(np.float32) if mask else arr


@lru_cache(maxsize=None)
def load_video(subject: str, position: int):
    """Return (frames, masks) for one video.

    frames: float32 array (N, 1, 64, 64) in [0, 1]
    masks:  float32 array (N, 3, 64, 64) with 1 = tissue
    """
    vid = video_id(position)
    frame_dir = ROOT / "PNG_Frames" / subject / str(vid)
    mask_dir = ROOT / "PNG_Masks" / subject / str(vid)
    numbers = _frame_numbers(frame_dir)
    frames = np.stack([_load_png(frame_dir / f"{n}.png") for n in numbers])[:, None]
    masks = np.stack([
        np.stack([_load_png(mask_dir / f"mask{k}" / f"{n}.png", mask=True) for k in (1, 2, 3)])
        for n in numbers
    ])
    return frames, masks


def load(subjects, positions):
    """Concatenate several videos. Returns (frames, masks, index) where index lists (subject, position, frame)."""
    xs, ys, index = [], [], []
    for s in subjects:
        for p in positions:
            x, y = load_video(s, p)
            xs.append(x)
            ys.append(y)
            index += [(s, p, i) for i in range(len(x))]
    return np.concatenate(xs), np.concatenate(ys), index
