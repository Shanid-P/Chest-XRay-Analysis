"""Shows which images the orientation model rotates, and what they look like after."""
import random
from collections import Counter

import matplotlib.pyplot as plt
from PIL import Image

from dataset_loader import ChestXrayDataset
from orientation import IMG_SIZE

ROOT = "./dataset/atrain"
MIN_ANGLE = 45.0
N_SHOW = 9

ds = ChestXrayDataset(ROOT, orient_weights="orientation_model.pth", min_angle=MIN_ANGLE, cache=False)

rotated = []                       # (path, angle)
for path, _ in ds.samples:
    img = Image.open(path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    angle = ds.corrector.predict_angle(img)
    if min(angle, 360 - angle) >= MIN_ANGLE:
        rotated.append((path, angle))

print(f"{len(rotated)} of {len(ds)} images would be rotated "
      f"({100 * len(rotated) / len(ds):.1f}%)")
print("Predicted angles:", dict(sorted(Counter(a for _, a in rotated).items())))

random.seed(0)
picks = random.sample(rotated, min(N_SHOW, len(rotated)))
fig, axes = plt.subplots(2, max(1, len(picks)), figsize=(2.2 * max(1, len(picks)), 5), squeeze=False)
for col, (path, angle) in enumerate(picks):
    img = Image.open(path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    fixed, _ = ds.corrector.correct(img, MIN_ANGLE)
    axes[0, col].imshow(img, cmap="gray"); axes[0, col].set_title(f"found {angle:.0f} deg", fontsize=8)
    axes[1, col].imshow(fixed, cmap="gray"); axes[1, col].set_title("corrected", fontsize=8)
    axes[0, col].axis("off"); axes[1, col].axis("off")
plt.tight_layout()
plt.savefig("orientation_preview.png", dpi=150)
plt.show()
