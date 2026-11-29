"""
Rebuild runs/densenet121_full/ from an ALREADY TRAINED model, so analysis.py works without retraining.

    python recover_results.py --log training_log.txt

What it does
  1. loads best_densenet121.pth
  2. re-evaluates it on the validation and test sets (predictions, metrics, confusion matrix, 95% CI)
  3. reads the epoch lines you copied from the terminal into training_log.txt (for the accuracy/loss curves)
  4. writes runs/densenet121_full/{best_model.pth, history.json, metrics.json, predictions.npz}
     and copies the best model to ./best_model.pth

Then run:  python analysis.py

Sanity check: the test accuracy it prints should match your terminal output. If it does not, you probably
trained WITHOUT orientation correction: run again with  --no-orient
"""
import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from dataset_loader import ChestXrayDataset
from model import ChestXrayDenseNet

CLASS_NAMES = ["covid", "normal", "pneumonia"]
NAN = float("nan")

# older format:  Epoch [3/15] Loss: 0.4889 Training Accuracy: 82.57% | Validation Accuracy: 81.58%
OLD = re.compile(r"Epoch \[(\d+)/(\d+)\]\s+Loss:\s*([\d.]+)\s+Training Accuracy:\s*([\d.]+)%\s*\|\s*"
                 r"Validation Accuracy:\s*([\d.]+)%")
# newer format:  Epoch [3/15] Train loss 0.4889 acc 82.57% | Val loss 0.5100 acc 81.58%
NEW = re.compile(r"Epoch \[(\d+)/(\d+)\]\s+Train loss\s*([\d.]+)\s+acc\s*([\d.]+)%\s*\|\s*"
                 r"Val loss\s*([\d.]+)\s+acc\s*([\d.]+)%")


def parse_log(text):
    h = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time"]}
    seen = {}
    for line in text.splitlines():
        m = NEW.search(line)
        if m:
            seen[int(m[1])] = (float(m[3]), float(m[4]), float(m[5]), float(m[6]))
            continue
        m = OLD.search(line)
        if m:
            seen[int(m[1])] = (float(m[3]), float(m[4]), NAN, float(m[5]))
    for ep in sorted(seen):                       # last occurrence of each epoch number wins
        tl, ta, vl, va = seen[ep]
        for k, v in zip(h, [tl, ta, vl, va, NAN, NAN]):
            h[k].append(v)
    return h


def read_text(path):
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    labels_all, preds_all, probs_all, paths_all = [], [], [], []
    for images, labels, paths in loader:
        images, labels = images.to(device), labels.to(device)
        out = model(images)
        loss_sum += criterion(out, labels).item() * labels.size(0)
        pred = out.argmax(1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        labels_all += labels.cpu().tolist()
        preds_all += pred.cpu().tolist()
        probs_all += out.softmax(1).cpu().tolist()
        paths_all += list(paths)
    return (loss_sum / total, 100.0 * correct / total, np.array(labels_all), np.array(preds_all),
            np.array(probs_all), np.array(paths_all))


def bootstrap_ci(labels, preds, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    c = (labels == preds).astype(float)
    accs = [100 * c[rng.integers(0, len(c), len(c))].mean() for _ in range(n)]
    return [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="best_densenet121.pth")
    ap.add_argument("--log", default=None, help="text file with the epoch lines copied from the terminal")
    ap.add_argument("--name", default="densenet121_full")
    ap.add_argument("--no-orient", action="store_true", help="the model was trained WITHOUT orientation correction")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.weights, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model = ChestXrayDenseNet(pretrained=False).to(device)
    model.load_state_dict(state)
    n_params = sum(p.numel() for p in model.parameters())

    orient = None if args.no_orient else "orientation_model.pth"
    train_ds = ChestXrayDataset("./dataset/atrain", orient_weights=None, cache=False)   # only counted
    val_ds = ChestXrayDataset("./dataset/bvalidate", orient_weights=orient)
    test_ds = ChestXrayDataset("./dataset/test", orient_weights=orient)
    crit = nn.CrossEntropyLoss()
    val_loss, val_acc, *_ = evaluate(model, DataLoader(val_ds, batch_size=32), crit, device)
    test_loss, test_acc, labels, preds, probs, paths = evaluate(model, DataLoader(test_ds, batch_size=32), crit, device)

    history = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time"]}
    best_epoch = 0
    if args.log:
        history = parse_log(read_text(args.log))
        n = len(history["val_acc"])
        print(f"Read {n} epochs from {args.log}")
        if n:
            best_epoch = int(np.argmax(history["val_acc"])) + 1      # first maximum, as in training
    else:
        print("No --log given: accuracy/loss curves will be skipped (everything else works).")

    run_dir = Path("runs") / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"name": args.name, "epochs": len(history["val_acc"]), "no_orient": args.no_orient,
           "no_augment": False, "no_pretrained": False, "recovered": True}
    torch.save({"model_state": state, "arch": "densenet121", "class_names": CLASS_NAMES, "epoch": best_epoch,
                "val_acc": val_acc, "val_loss": val_loss, "orient": not args.no_orient, "img_size": 224,
                "config": cfg}, run_dir / "best_model.pth")
    json.dump(history, open(run_dir / "history.json", "w"), indent=2)
    np.savez(run_dir / "predictions.npz", labels=labels, preds=preds, probs=probs, paths=paths)

    cm = confusion_matrix(labels, preds, labels=[0, 1, 2])
    report = classification_report(labels, preds, labels=[0, 1, 2], target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    metrics = {
        "run": args.name, "config": cfg, "device": str(device), "n_params": n_params,
        "epochs_run": len(history["val_acc"]), "train_time_s": NAN,
        "best_epoch": best_epoch, "best_val_acc": val_acc, "best_val_loss": val_loss,
        "test_acc": test_acc, "test_loss": test_loss, "test_acc_ci95": bootstrap_ci(labels, preds),
        "report": report, "confusion_matrix": cm.tolist(), "pneumonia_as_normal": int(cm[2, 1]),
        "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds),
    }
    json.dump(metrics, open(run_dir / "metrics.json", "w"), indent=2)

    shutil.copy(run_dir / "best_model.pth", "best_model.pth")
    json.dump({"run": args.name, "val_acc": val_acc, "test_acc": test_acc}, open("best_model_info.json", "w"), indent=2)

    print(f"\nValidation accuracy of the saved model: {val_acc:.2f}%")
    print(f"Test accuracy: {test_acc:.2f}%   <- compare with your terminal output")
    print("Confusion matrix:\n", cm)
    print(f"\nSaved to {run_dir}/ and ./best_model.pth\nNow run: python analysis.py")


if __name__ == "__main__":
    main()
