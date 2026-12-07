import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class MobileNetFrames(nn.Module):
    """MobileNetV3-Small on every frame, features averaged over time.

    A learnable 1x1 conv maps the radar channels to the 3 channels MobileNet
    expects, and frames are upsampled to ``size`` so the network does not
    shrink them to nothing. ``pretrained=True`` loads ImageNet weights, which
    needs internet the first time (enable it in Kaggle's notebook settings).
    """

    def __init__(self, cin, n_classes, pretrained=False, size=64):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        net = mobilenet_v3_small(weights=weights)
        self.adapt = nn.Conv2d(cin, 3, 1)
        self.features = net.features
        self.size = size
        self.head = nn.Linear(576, n_classes)

    def forward(self, x):
        B, L = x.shape[:2]
        z = self.adapt(x.flatten(0, 1))
        z = F.interpolate(z, size=(self.size, self.size), mode="bilinear", align_corners=False)
        z = F.adaptive_avg_pool2d(self.features(z), 1).flatten(1)
        return self.head(z.view(B, L, -1).mean(1))
