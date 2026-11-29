"""
Self-supervised training of the orientation estimator. NO labels needed.

Idea: take your training X-rays (most are upright), rotate each by a random
angle, and train a CNN to predict that angle. The network learns what an
upright chest looks like.

Some of your training images are NOT upright (e.g. the sideways one). They
start out wrongly labelled as "upright". To handle that, training runs in
rounds: after each round the model finds the clearly-rotated training images,
rotates them upright, and the next round learns from the cleaned data.

Only ./dataset/atrain is used (never validation or test images).
Run:  python train_orientation.py      ->  orientation_model.pth
"""
import random
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from orientation import EST_SIZE, IMG_SIZE, N_BINS, STEP, OrientationNet, to_estimator_input

TRAIN_DIR = Path("./dataset/atrain")
CLASSES = ["covid", "normal", "pneumonia"]
ROUNDS = 3
EPOCHS_PER_ROUND = 12
BATCH_SIZE = 64
HOLDOUT_FRACTION = 0.10
FIX_MIN_DEVIATION = 45.0     # only auto-fix training images that are off by >= this
FIX_MIN_CONFIDENCE = 0.5
SEED = 0

random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RotationPretext(Dataset):
    """Random rotation of an (assumed upright) image; label = nearest 10-deg bin."""

    def __init__(self, bases, train=True):
        self.bases = bases
        self.train = train

    def __len__(self):
        return len(self.bases)

    def __getitem__(self, i):
        img = self.bases[i]
        if self.train and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)      # still upright, just mirrored
        angle = random.uniform(0.0, 360.0)                  # continuous angle -> every sample
        label = int(round(angle / STEP)) % N_BINS           # is interpolated, no blur cue
        rotated = img.rotate(angle, resample=Image.BILINEAR, fillcolor=0)
        return to_estimator_input(rotated), label


def load_bases():
    paths = []
    for c in CLASSES:
        for p in (TRAIN_DIR / c).glob("*"):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                paths.append(p)
    bases = []
    for p in paths:
        img = Image.open(p).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        bases.append(img.resize((EST_SIZE, EST_SIZE), Image.BILINEAR))
    return bases


@torch.no_grad()
def predict_bases(model, bases):
    """Predicted current rotation (deg) and confidence for each unrotated base image."""
    model.eval()
    angles, confs = [], []
    for i in range(0, len(bases), 128):
        x = torch.stack([to_estimator_input(b) for b in bases[i:i + 128]]).to(device)
        prob = model(x).softmax(1)
        conf, idx = prob.max(1)
        angles += (idx.cpu() * STEP).tolist()
        confs += conf.cpu().tolist()
    return angles, confs


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    exact = near = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        diff = (pred - y).abs()
        diff = torch.minimum(diff, N_BINS - diff)           # circular distance
        exact += (diff == 0).sum().item()
        near += (diff <= 1).sum().item()
        total += y.size(0)
    return 100 * exact / total, 100 * near / total


def main():
    bases = load_bases()
    print(f"Loaded {len(bases)} training images. Device: {device}")
    random.shuffle(bases)
    n_hold = max(1, int(len(bases) * HOLDOUT_FRACTION))
    hold, train_bases = bases[:n_hold], bases[n_hold:]

    hold_loader = DataLoader(RotationPretext(hold, train=False), batch_size=BATCH_SIZE)
    model = OrientationNet().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    for rnd in range(ROUNDS):
        print(f"\n=== Round {rnd + 1}/{ROUNDS} ===")
        loader = DataLoader(RotationPretext(train_bases), batch_size=BATCH_SIZE, shuffle=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

        for epoch in range(EPOCHS_PER_ROUND):
            model.train()
            running = 0.0
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
                running += loss.item()
            if (epoch + 1) % 3 == 0 or epoch == EPOCHS_PER_ROUND - 1:
                ex, nr = evaluate(model, hold_loader)
                print(f"  epoch {epoch + 1:2d}  loss {running / len(loader):.3f}  "
                      f"holdout exact-bin {ex:.1f}%  within +-10deg {nr:.1f}%")

        # clean the training set: rotate clearly-sideways images upright
        if rnd < ROUNDS - 1:
            angles, confs = predict_bases(model, train_bases)
            fixed = 0
            for i, (a, c) in enumerate(zip(angles, confs)):
                if min(a, 360 - a) >= FIX_MIN_DEVIATION and c >= FIX_MIN_CONFIDENCE:
                    train_bases[i] = train_bases[i].rotate(-a, resample=Image.BILINEAR, fillcolor=0)
                    fixed += 1
            print(f"  cleaned {fixed} training images that were not upright")

    torch.save(model.state_dict(), "orientation_model.pth")
    print("\nSaved orientation_model.pth")


if __name__ == "__main__":
    main()
