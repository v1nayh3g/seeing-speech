"""USC 75-Speaker VCV clips: 18 vowel-consonant-vowel utterances (ABA, ADA, ..., UTU) by 74 speakers.

Each clip is 7 MRI frames (84x84). Each clip also has expert annotations per frame:
three vocal-tract contours plus seven landmarks (lips, tongue tip, velum, glottis...).

    from data import load
    d = load()            # first call reads the mp4/.mat files and caches them to cache/vcv.npz
    d["video"].shape      # (N, 7, 1, 84, 84)  float32 in [0, 1]
    d["shape"].shape      # (N, 7, 134)        contour + landmark coordinates / 84
"""
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rtmri import DATA_DIR  # noqa: E402

ROOT = DATA_DIR / "usc_75_speaker" / "VCV Sequences"
CACHE = HERE / "cache" / "vcv.npz"
CLASSES = ["ABA", "ADA", "AGA", "APA", "ATA", "AKA",
           "EBE", "EDE", "EGE", "EPE", "ETE", "EKE",
           "UBU", "UDU", "UGU", "UPU", "UTU", "UKU"]   # ordered by vowel, then place, then voicing
N_FRAMES, SIZE, CONTOUR_POINTS = 7, 84, 20
LANDMARKS = ["UL", "LL", "POC", "VELM", "GLT_Beg", "Ton_Beg", "Ton_End"]
FILE = re.compile(r"^([A-Z]{3})-sub(\d+)\.mp4$")

# The three things a consonant-in-context is made of
VOWEL = {c: c[0] for c in CLASSES}
PLACE = {c: {"B": "lips", "P": "lips", "D": "tongue tip", "T": "tongue tip", "G": "tongue back", "K": "tongue back"}[c[1]]
         for c in CLASSES}
VOICED = {c: c[1] in "BDG" for c in CLASSES}


def read_video(path):
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        frames.append(cv2.resize(g, (SIZE, SIZE)) if g.shape != (SIZE, SIZE) else g)
    cap.release()
    frames = (frames + frames[-1:] * N_FRAMES)[:N_FRAMES]  # pad short clips with the last frame
    return np.stack(frames)[:, None].astype(np.float32) / 255


def resample(curve, n=CONTOUR_POINTS):
    """Resample a polyline to n points equally spaced along its length, so every contour has the same size."""
    curve = np.asarray(curve, dtype=np.float32).reshape(-1, 2)
    if len(curve) < 2:
        return np.zeros((n, 2), np.float32)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, curve[:, 0]), np.interp(t, s, curve[:, 1])], axis=1)


def read_annotation(path):
    """Per-frame shape vector: 3 contours x 20 points + 7 landmarks, as (x, y) / 84. Also returns raw contours for plotting."""
    ann = np.atleast_1d(loadmat(path, squeeze_me=True, struct_as_record=False)["annotation"])
    feats, contours = [], []
    for a in list(ann[:N_FRAMES]) + [ann[-1]] * (N_FRAMES - len(ann)):
        cs = [resample(getattr(a, f"contour{i}")) for i in (1, 2, 3)]
        lm = [np.asarray(getattr(a, k), np.float32).reshape(-1)[:2] for k in LANDMARKS]
        lm = [x if x.size == 2 else np.zeros(2, np.float32) for x in lm]
        feats.append(np.concatenate([*(c.ravel() for c in cs), *lm]) / SIZE)
        contours.append(np.stack(cs))
    return np.stack(feats).astype(np.float32), np.stack(contours).astype(np.float32)


def build():
    video, shape, contours, labels, subjects = [], [], [], [], []
    for cls in CLASSES:
        for mp4 in sorted((ROOT / "Videos" / cls).iterdir()):
            m = FILE.match(mp4.name)
            ann = ROOT / "Annotations" / cls / mp4.with_suffix(".mat").name
            if not m or m.group(1) != cls or not ann.exists():
                continue
            f, c = read_annotation(ann)
            video.append(read_video(mp4))
            shape.append(f)
            contours.append(c)
            labels.append(CLASSES.index(cls))
            subjects.append(m.group(2))
    d = dict(video=np.stack(video), shape=np.stack(shape), contours=np.stack(contours),
             label=np.array(labels), subject=np.array(subjects))
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, **d)
    return d


def load():
    if CACHE.exists():
        return dict(np.load(CACHE))
    return build()


if __name__ == "__main__":
    d = load()
    print({k: v.shape for k, v in d.items()}, f"{len(set(d['subject']))} speakers")
