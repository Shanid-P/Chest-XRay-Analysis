"""
Result and accuracy of the rotation-correction stage (needs orientation_model.pth + torch).

    python evaluate_orientation.py

Your dataset has no ground-truth orientation labels, so accuracy is measured on the TEST images
(never used to train the orientation model) like this:
    every test image is rotated by a known random angle (half of them by exactly 0/90/180/270 deg,
    half by a random angle), the model estimates the angle, and the estimate is compared with the truth.
Separately, the unmodified test images are scanned to show how many real ones the model rotates.

Output in results/orientation/:
    orientation_accuracy.png            true vs predicted angle + error histogram
    orientation_examples_synthetic.png  rotated test X-ray -> corrected X-ray
    orientation_real_test_examples.png  real test images the model rotated (before -> after)
    orientation_summary.json / .txt     all numbers for the slide
"""
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

TEST_DIR = Path("./dataset/test")
CLASSES = ["covid", "normal", "pneumonia"]
EXT = {".png", ".jpg", ".jpeg"}
OUT = Path("results/orientation")
MIN_ANGLE = 45.0
SEED = 0

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})


def angle_error(a, b):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float)) % 360
    return np.minimum(d, 360 - d)


def compute_metrics(true, pred):
    true, pred = np.asarray(true, float), np.asarray(pred, float)
    err = angle_error(true, pred)
    quad = np.isin(true, [0, 90, 180, 270])
    return {
        "n_test_images": int(len(true)),
        "exact_10deg_bin_acc_%": float(100 * np.mean(np.round(true / 10) % 36 == np.round(pred / 10) % 36)),
        "within_10deg_%": float(100 * np.mean(err <= 10)),
        "within_20deg_%": float(100 * np.mean(err <= 20)),
        "mean_abs_error_deg": float(err.mean()),
        "median_abs_error_deg": float(np.median(err)),
        "n_exact_90deg_turns": int(quad.sum()),
        "exact_90deg_turns_within_10deg_%": float(100 * np.mean(err[quad] <= 10)) if quad.any() else None,
    }


def plot_accuracy(true, pred, path):
    err = angle_error(true, pred)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].scatter(true, pred, s=8, alpha=0.5, color="#1f4e79")
    ax[0].plot([0, 360], [0, 360], "r--", lw=1, label="perfect")
    ax[0].set(title="Estimated vs true rotation", xlabel="True rotation (deg)", ylabel="Estimated rotation (deg)",
              xlim=(0, 360), ylim=(0, 360))
    ax[0].legend()
    ax[1].hist(err, bins=np.arange(0, 185, 5), color="#1f4e79")
    ax[1].axvline(10, color="red", ls="--", label="10 deg")
    ax[1].set(title=f"Angle error (mean {err.mean():.1f} deg, median {np.median(err):.1f} deg)",
              xlabel="Absolute error (deg)", ylabel="# images")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_pairs(pairs, title, path):
    """pairs: list of (before PIL, after PIL, caption)"""
    if not pairs:
        return
    fig, axes = plt.subplots(2, len(pairs), figsize=(2.6 * len(pairs), 5.8), squeeze=False)
    for c, (b, a, cap) in enumerate(pairs):
        axes[0, c].imshow(b, cmap="gray")
        axes[0, c].set_title(cap, fontsize=8)
        axes[1, c].imshow(a, cmap="gray")
        axes[1, c].set_title("corrected", fontsize=8)
        for r in (0, 1):
            axes[r, c].axis("off")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    from orientation import IMG_SIZE, OrientationCorrector

    OUT.mkdir(parents=True, exist_ok=True)
    corr = OrientationCorrector("orientation_model.pth")
    rng = random.Random(SEED)
    paths = sorted(p for c in CLASSES for p in (TEST_DIR / c).glob("*") if p.suffix.lower() in EXT)
    print(f"Evaluating on {len(paths)} test images ...")

    base = lambda p: Image.open(p).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    true, pred, real_found = [], [], []
    for p in paths:
        img = base(p)
        ang = float(rng.choice([0, 90, 180, 270])) if rng.random() < 0.5 else rng.uniform(0, 360)
        true.append(ang)
        pred.append(corr.predict_angle(img.rotate(ang, resample=Image.BILINEAR, fillcolor=0)))
        real_angle = corr.predict_angle(img)                       # the untouched real image
        if min(real_angle, 360 - real_angle) >= MIN_ANGLE:
            real_found.append((p, real_angle))

    metrics = compute_metrics(true, pred)
    metrics["real_test_images_rotated_by_model"] = len(real_found)
    metrics["real_test_images_rotated_%"] = float(100 * len(real_found) / len(paths))
    json.dump(metrics, open(OUT / "orientation_summary.json", "w"), indent=2)
    text = "\n".join(f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}" for k, v in metrics.items())
    (OUT / "orientation_summary.txt").write_text(text + "\n")
    print(text)

    plot_accuracy(true, pred, OUT / "orientation_accuracy.png")

    idx = rng.sample(range(len(paths)), min(8, len(paths)))          # synthetic examples
    pairs = []
    for i in idx:
        rot = base(paths[i]).rotate(true[i], resample=Image.BILINEAR, fillcolor=0)
        fixed, _ = corr.correct(rot, MIN_ANGLE)
        pairs.append((rot, fixed, f"rotated {true[i]:.0f} deg\nfound {pred[i]:.0f} deg"))
    plot_pairs(pairs, "Rotated test X-ray (top) and after correction (bottom)", OUT / "orientation_examples_synthetic.png")

    pairs = []                                                         # real examples
    for p, a in rng.sample(real_found, min(8, len(real_found))):
        img = base(p)
        pairs.append((img, corr.correct(img, MIN_ANGLE)[0], f"found {a:.0f} deg"))
    plot_pairs(pairs, "Real test X-rays the model rotated: before (top) and after (bottom)",
               OUT / "orientation_real_test_examples.png")
    print(f"\nFigures and numbers are in {OUT}/")


if __name__ == "__main__":
    main()
