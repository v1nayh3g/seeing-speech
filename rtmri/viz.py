"""Plot helpers: one colour-blind-safe palette, mask outlines on MRI frames, and GIF export."""
import cv2
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito: distinguishable for common colour-vision deficiencies.
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
MASK_COLORS = ["#E69F00", "#56B4E9", "#CC79A7"]  # C1, C2, C3 outlines (also drawn with different widths)

STYLE = {
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
}


def use_style():
    plt.rcParams.update(STYLE)


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def outline(frame, masks, colors=MASK_COLORS, scale=6, thickness=(2, 2, 2)):
    """Upscale a grayscale frame and draw each binary mask's boundary on it. Returns an RGB uint8 image."""
    h, w = frame.shape
    big = cv2.resize((frame * 255).astype(np.uint8), (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(big, cv2.COLOR_GRAY2RGB)
    for m, c, t in zip(masks, colors, thickness):
        m_big = cv2.resize(m.astype(np.uint8), (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(m_big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, contours, -1, hex_to_rgb(c), t, lineType=cv2.LINE_AA)
    return rgb


def label(img, text, pos=(8, 22), size=0.6):
    out = img.copy()
    cv2.putText(out, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def save_gif(frames, path, fps=8):
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, duration=1 / fps, loop=0)
