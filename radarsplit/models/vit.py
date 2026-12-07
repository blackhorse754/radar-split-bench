import torch
import torch.nn as nn


def _encoder(dim, depth, heads):
    layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=2 * dim, dropout=0.1,
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class FactorisedViT(nn.Module):
    """Spatial transformer inside each frame, then temporal transformer across
    frames (ViViT "factorised encoder"), sized for TinyML.

    The thesis version used dim=1024 and depth 6 (about 40M parameters) and
    applied softmax over the batch dimension. This one returns raw logits;
    the loss applies softmax over classes.
    """

    def __init__(self, cin, H, W, L, n_classes, patch=8, dim=64, depth_s=2, depth_t=2, heads=4):
        super().__init__()
        ph, pw = min(patch, H), min(patch, W)
        self.embed = nn.Conv2d(cin, dim, (ph, pw), stride=(ph, pw))
        n_tok = (H // ph) * (W // pw)
        self.cls_s = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_s = nn.Parameter(torch.randn(1, n_tok + 1, dim) * 0.02)
        self.spatial = _encoder(dim, depth_s, heads)
        self.cls_t = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_t = nn.Parameter(torch.randn(1, L + 1, dim) * 0.02)
        self.temporal = _encoder(dim, depth_t, heads)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        B, L = x.shape[:2]
        t = self.embed(x.flatten(0, 1)).flatten(2).transpose(1, 2)  # (B*L, N, D)
        t = torch.cat([self.cls_s.expand(len(t), -1, -1), t], 1) + self.pos_s
        f = self.spatial(t)[:, 0].view(B, L, -1)  # one vector per frame
        f = torch.cat([self.cls_t.expand(B, -1, -1), f], 1) + self.pos_t[:, : L + 1]
        return self.head(self.norm(self.temporal(f)[:, 0]))
