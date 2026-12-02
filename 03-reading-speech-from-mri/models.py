"""One small model, three inputs.

    video  : each MRI frame -> small CNN -> feature   \
    shape  : each frame's contours+landmarks -> MLP     >-> GRU over the 7 frames -> 18 classes
    fusion : both features concatenated               /
"""
import torch
from torch import nn


def frame_cnn(dim):
    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Dropout(0.3), nn.Linear(128, dim), nn.ReLU())


def shape_mlp(n_in, dim):
    return nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, dim), nn.ReLU())


class Reader(nn.Module):
    def __init__(self, inputs="fusion", n_shape=134, n_classes=18, dim=64):
        super().__init__()
        self.use_video = inputs in ("video", "fusion")
        self.use_shape = inputs in ("shape", "fusion")
        self.video = frame_cnn(dim) if self.use_video else None
        self.shape = shape_mlp(n_shape, dim) if self.use_shape else None
        n = dim * (self.use_video + self.use_shape)
        self.gru = nn.GRU(n, 64, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, video=None, shape=None):
        feats = []
        if self.use_video:
            b, t = video.shape[:2]
            feats.append(self.video(video.flatten(0, 1)).view(b, t, -1))
        if self.use_shape:
            feats.append(self.shape(shape))
        out, _ = self.gru(torch.cat(feats, dim=-1))
        return self.head(out.mean(dim=1))
