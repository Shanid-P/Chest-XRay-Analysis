"""
Orientation correction for chest X-rays.

A small CNN is trained (train_orientation.py) to predict how far an image is
rotated from upright, in 10-degree bins (36 classes). At data-loading time the
predicted angle is undone, so every image ends up upright.
"""
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

N_BINS = 36
STEP = 360.0 / N_BINS          # 10 degrees per bin
EST_SIZE = 128                 # resolution the estimator works at
IMG_SIZE = 224                 # resolution of the images given to your classifier


def _circle_mask(size):
    yy, xx = np.mgrid[:size, :size]
    c = (size - 1) / 2.0
    r = size / 2.0 - 1.0
    return (((yy - c) ** 2 + (xx - c) ** 2) <= r ** 2).astype(np.float32)


# The estimator only sees the inscribed circle. A rotated square has black
# corners; without the mask the network could "cheat" by looking at them.
_MASK = _circle_mask(EST_SIZE)


def to_estimator_input(img: Image.Image) -> torch.Tensor:
    """PIL image -> (1, EST_SIZE, EST_SIZE) tensor, centred and circle-masked."""
    img = img.convert("L").resize((EST_SIZE, EST_SIZE), Image.BILINEAR)
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - 0.5) * _MASK
    return torch.from_numpy(arr).unsqueeze(0)


class OrientationNet(nn.Module):
    def __init__(self, n_bins: int = N_BINS):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1),
                nn.BatchNorm2d(o),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 128))
        self.pool = nn.AdaptiveAvgPool2d(4)     # keeps coarse spatial layout
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 4 * 4, n_bins))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


class OrientationCorrector:
    """Loads trained weights and rotates images back to upright."""

    def __init__(self, weights_path: str, device: str = "cpu"):
        self.device = device
        self.net = OrientationNet()
        self.net.load_state_dict(torch.load(weights_path, map_location=device))
        self.net.to(device).eval()

    @torch.no_grad()
    def predict_angle(self, img: Image.Image) -> float:
        """Counter-clockwise rotation (0..350 deg) the image currently has."""
        x = to_estimator_input(img).unsqueeze(0).to(self.device)
        return float(self.net(x).argmax(1).item() * STEP)

    def correct(self, img: Image.Image, min_angle: float = 45.0):
        """
        Returns (upright_image, angle_that_was_removed).
        Deviations smaller than `min_angle` are left alone, so images that are
        already upright are never touched by small estimation errors.
        """
        angle = self.predict_angle(img)
        if min(angle, 360.0 - angle) < min_angle:
            return img, 0.0
        return img.rotate(-angle, resample=Image.BILINEAR, fillcolor=0), angle
