import torch
import torch.nn as nn


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2))


class FrameEncoder(nn.Module):
    """Small 2D CNN applied to every Range-Doppler frame independently."""

    def __init__(self, cin: int, width: int = 16):
        super().__init__()
        self.net = nn.Sequential(_block(cin, width), _block(width, 2 * width), _block(2 * width, 4 * width),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.out_dim = 4 * width

    def forward(self, x):  # (B, L, C, H, W) -> (B, L, D)
        B, L = x.shape[:2]
        return self.net(x.flatten(0, 1)).view(B, L, -1)


class CNNAvg(nn.Module):
    def __init__(self, cin, n_classes, width=16):
        super().__init__()
        self.enc = FrameEncoder(cin, width)
        self.head = nn.Linear(self.enc.out_dim, n_classes)

    def forward(self, x):
        return self.head(self.enc(x).mean(1))


class CausalConv(nn.Module):
    def __init__(self, ch, dilation):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(ch, ch, 3, dilation=dilation)
        self.bn = nn.BatchNorm1d(ch)

    def forward(self, x):  # residual causal block, (B, D, L)
        y = self.conv(nn.functional.pad(x, (self.pad, 0)))
        return x + torch.relu(self.bn(y))


class CNNTCN(nn.Module):
    """Per-frame CNN + temporal convolutional network, in the spirit of TinyRadarNN."""

    def __init__(self, cin, n_classes, width=16, levels=3):
        super().__init__()
        self.enc = FrameEncoder(cin, width)
        d = self.enc.out_dim
        self.tcn = nn.Sequential(*[CausalConv(d, 2 ** i) for i in range(levels)])
        self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        h = self.tcn(self.enc(x).transpose(1, 2))  # (B, D, L)
        return self.head(h[:, :, -1])
