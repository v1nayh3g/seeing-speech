"""A compact U-Net that predicts the three air-tissue boundary masks at once."""
import torch
import torch.nn as nn


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """64x64 grayscale frame in, three 64x64 mask logits out (one channel per mask)."""

    def __init__(self, width: int = 32, n_masks: int = 3):
        super().__init__()
        w = width
        self.enc1, self.enc2, self.enc3 = block(1, w), block(w, 2 * w), block(2 * w, 4 * w)
        self.bottom = block(4 * w, 8 * w)
        self.pool = nn.MaxPool2d(2)
        self.up3, self.dec3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, 2), block(8 * w, 4 * w)
        self.up2, self.dec2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), block(4 * w, 2 * w)
        self.up1, self.dec1 = nn.ConvTranspose2d(2 * w, w, 2, 2), block(2 * w, w)
        self.head = nn.Conv2d(w, n_masks, 1)

    def encode(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        return e1, e2, e3, self.bottom(self.pool(e3))

    def forward(self, x):
        e1, e2, e3, b = self.encode(x)
        d3 = self.dec3(torch.cat([self.up3(b), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)

    @torch.no_grad()
    def embed(self, x):
        """One vector per frame (global-average-pooled bottleneck). Used to compare frames."""
        return self.encode(x)[-1].mean(dim=(2, 3))
