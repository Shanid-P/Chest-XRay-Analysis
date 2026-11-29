"""
Generates every figure and table for the slides from the runs saved by train.py.

    python analysis.py                    # all runs found in runs/, main run = best validation accuracy
    python analysis.py --main no_augmentation
    python analysis.py --no-gradcam       # skip Grad-CAM (needs torch + dataset)

Output:
    results/<main_run>/   detailed figures of the main run
    results/comparison/   figures + tables comparing all runs
"""
import argparse
import csv
import json
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import (auc, average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize

CLASS_NAMES = ["covid", "normal", "pneumonia"]
NICE = {"covid": "COVID-19", "normal": "Normal", "pneumonia": "Pneumonia"}
RUN_LABELS = {
    "densenet121_full": "DenseNet-121 (full method)",
    "no_orientation": "w/o orientation correction",
    "no_augmentation": "w/o augmentation",
    "from_scratch": "w/o ImageNet pretraining",
}
RUNS_DIR, RESULTS_DIR = Path("runs"), Path("results")
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  saved", path)


def label_of(name):
    return RUN_LABELS.get(name, name)


def load_run(name):
    d = RUNS_DIR / name
    p = np.load(d / "predictions.npz")
    return {"name": name, "dir": d,
            "hist": json.load(open(d / "history.json")),
            "m": json.load(open(d / "metrics.json")),
            "labels": p["labels"], "preds": p["preds"], "probs": p["probs"], "paths": p["paths"]}


# --------------------------------------------------------------------------- #
# 1. Training curves
# --------------------------------------------------------------------------- #
def plot_training_curves(run, out):
    h, m = run["hist"], run["m"]
    ep = np.arange(1, len(h["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ep, h["train_loss"], "o-", label="Train")
    ax[0].plot(ep, h["val_loss"], "s-", label="Validation")
    ax[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    ax[1].plot(ep, h["train_acc"], "o-", label="Train")
    ax[1].plot(ep, h["val_acc"], "s-", label="Validation")
    ax[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy (%)")
    for a in ax[:2]:
        a.axvline(m["best_epoch"], ls="--", color="gray", label=f"Best epoch ({m['best_epoch']})")
        a.legend()
    ax[2].plot(ep, h["lr"], "o-", color="purple")
    ax[2].set(title="Learning rate (cosine schedule)", xlabel="Epoch", ylabel="LR")
    ax[2].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    save(fig, out / "training_curves.png")


def plot_accuracy_loss(run, out):
    """Two separate figures for the slides: accuracy_curve.png and loss_curve.png."""
    h, m = run["hist"], run["m"]
    n = len(h["train_loss"])
    if n == 0:
        print("  no epoch history (no --log given in recover_results.py) - skipping curves")
        return
    ep = np.arange(1, n + 1)
    for key, title, ylabel, fname in [("acc", "Training and validation accuracy", "Accuracy (%)", "accuracy_curve.png"),
                                      ("loss", "Training and validation loss", "Cross-entropy loss", "loss_curve.png")]:
        fig, ax = plt.subplots(figsize=(7, 4.6))
        ax.plot(ep, h[f"train_{key}"], "o-", label="Training")
        val = np.array(h[f"val_{key}"], dtype=float)
        if np.isnan(val).all():
            ax.text(0.5, 0.92, "validation loss was not recorded in this run", transform=ax.transAxes,
                    ha="center", fontsize=9, color="gray")
        else:
            ax.plot(ep, val, "s-", label="Validation")
        if m["best_epoch"] > 0:
            ax.axvline(m["best_epoch"], ls="--", color="gray", label=f"Best epoch ({m['best_epoch']})")
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
        ax.legend()
        save(fig, out / fname)


def plot_roc(run, out):
    """ROC curves, one-vs-rest, with AUC per class and macro AUC."""
    y, probs = label_binarize(run["labels"], classes=[0, 1, 2]), run["probs"]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for i, c in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y[:, i], probs[:, i])
        ax.plot(fpr, tpr, lw=2, color=COLORS[i], label=f"{NICE[c]} (AUC = {auc(fpr, tpr):.3f})")
    macro = roc_auc_score(y, probs, average="macro")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(title=f"ROC curves, one-vs-rest (macro AUC = {macro:.3f})", xlabel="False positive rate",
           ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower right")
    save(fig, out / "roc_curves.png")
    return macro


# --------------------------------------------------------------------------- #
# 2. Overfitting analysis
# --------------------------------------------------------------------------- #
def overfitting_analysis(run, out):
    h = run["hist"]
    tl, vl = np.array(h["train_loss"]), np.array(h["val_loss"])
    ta, va = np.array(h["train_acc"]), np.array(h["val_acc"])
    ep = np.arange(1, len(tl) + 1)
    gap = ta - va
    min_vl_ep = int(np.argmin(vl)) + 1
    vl_rise = 100 * (vl[-1] - vl.min()) / vl.min()
    final_gap = gap[-1]

    if final_gap > 10 or (vl_rise > 20 and tl[-1] < tl[min_vl_ep - 1]):
        verdict = "OVERFITTING"
    elif final_gap > 5 or vl_rise > 10:
        verdict = "MILD OVERFITTING"
    else:
        verdict = "NO SIGNIFICANT OVERFITTING"

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ep, tl, "o-", label="Train loss")
    ax[0].plot(ep, vl, "s-", label="Validation loss")
    ax[0].axvline(min_vl_ep, ls="--", color="gray", label=f"Min. val loss (epoch {min_vl_ep})")
    if min_vl_ep < len(ep):
        ax[0].axvspan(min_vl_ep, len(ep), color="red", alpha=0.08, label="Overfitting zone")
    ax[0].set(title="Where does validation loss stop improving?", xlabel="Epoch", ylabel="Loss")
    ax[0].legend()

    colors = ["#2ca02c" if g <= 5 else "#ff7f0e" if g <= 10 else "#d62728" for g in gap]
    ax[1].bar(ep, gap, color=colors)
    ax[1].axhline(5, ls="--", color="orange", label="5% (mild)")
    ax[1].axhline(10, ls="--", color="red", label="10% (overfitting)")
    ax[1].axhline(0, color="black", lw=0.8)
    ax[1].set(title="Generalisation gap = train acc - val acc", xlabel="Epoch", ylabel="Gap (% points)")
    ax[1].legend()
    fig.suptitle(f"Overfitting check: {verdict}", fontweight="bold")
    save(fig, out / "overfitting_analysis.png")

    text = (
        f"Run: {run['name']}\n"
        f"Epochs run: {len(ep)} | best epoch (val acc): {run['m']['best_epoch']} | min val-loss epoch: {min_vl_ep}\n"
        f"Final train acc: {ta[-1]:.2f}% | final val acc: {va[-1]:.2f}% | gap: {final_gap:.2f} points\n"
        f"Max gap over training: {gap.max():.2f} points\n"
        f"Val loss rise from minimum to last epoch: {vl_rise:.1f}%\n"
        f"Verdict (heuristic: gap>10 or val-loss rise>20% while train loss falls = overfitting; "
        f"gap>5 or rise>10% = mild): {verdict}\n"
        "Note: training accuracy is measured WITH augmentation and in train mode, so it can be "
        "slightly pessimistic compared with validation accuracy.\n"
    )
    (out / "overfitting_report.txt").write_text(text)
    print(text)
    return verdict


# --------------------------------------------------------------------------- #
# 3. Confusion matrices
# --------------------------------------------------------------------------- #
def plot_confusion(run, out):
    cm = confusion_matrix(run["labels"], run["preds"], labels=[0, 1, 2])
    cmn = cm / cm.sum(axis=1, keepdims=True)
    names = [NICE[c] for c in CLASS_NAMES]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a, data, title, fmt in [(ax[0], cm, "Confusion matrix (counts)", "d"),
                                (ax[1], cmn, "Confusion matrix (row-normalised = recall)", ".1%")]:
        im = a.imshow(data, cmap="Blues")
        a.set(title=title, xlabel="Predicted", ylabel="Actual", xticks=range(3), yticks=range(3),
              xticklabels=names, yticklabels=names)
        a.grid(False)
        for i in range(3):
            for j in range(3):
                a.text(j, i, format(data[i, j], fmt), ha="center", va="center",
                       color="white" if data[i, j] > data.max() / 2 else "black", fontsize=12)
        fig.colorbar(im, ax=a, fraction=0.046)
    save(fig, out / "confusion_matrix.png")


# --------------------------------------------------------------------------- #
# 4. Per-class metrics (bar chart + table)
# --------------------------------------------------------------------------- #
def plot_per_class_metrics(run, out):
    rep = run["m"]["report"]
    metrics = ["precision", "recall", "f1-score"]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, met in enumerate(metrics):
        vals = [rep[c][met] * 100 for c in CLASS_NAMES]
        bars = ax.bar(x + (k - 1) * 0.26, vals, 0.26, label=met.capitalize())
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", fontsize=8)
    ax.set(xticks=x, xticklabels=[NICE[c] for c in CLASS_NAMES], ylabel="%",
           title="Per-class precision / recall / F1 (test set)", ylim=(max(0, min(
               rep[c][mt] * 100 for c in CLASS_NAMES for mt in metrics) - 10), 105))
    ax.legend(loc="lower right")
    save(fig, out / "per_class_metrics.png")

    rows = [[NICE[c], f"{rep[c]['precision'] * 100:.2f}", f"{rep[c]['recall'] * 100:.2f}",
             f"{rep[c]['f1-score'] * 100:.2f}", int(rep[c]["support"])] for c in CLASS_NAMES]
    rows.append(["Macro avg", f"{rep['macro avg']['precision'] * 100:.2f}", f"{rep['macro avg']['recall'] * 100:.2f}",
                 f"{rep['macro avg']['f1-score'] * 100:.2f}", int(rep["macro avg"]["support"])])
    rows.append(["Weighted avg", f"{rep['weighted avg']['precision'] * 100:.2f}",
                 f"{rep['weighted avg']['recall'] * 100:.2f}", f"{rep['weighted avg']['f1-score'] * 100:.2f}",
                 int(rep["weighted avg"]["support"])])
    lo, hi = run["m"]["test_acc_ci95"]
    rows.append(["Accuracy", "", "", f"{run['m']['test_acc']:.2f}", f"95% CI {lo:.1f}-{hi:.1f}"])
    render_table(["Class", "Precision %", "Recall %", "F1 %", "Support"], rows,
                 out / "metrics_table.png", "Test-set metrics")
    with open(out / "metrics_table.csv", "w", newline="") as f:
        csv.writer(f).writerows([["Class", "Precision", "Recall", "F1", "Support"]] + rows)


def render_table(header, rows, path, title=None, col_width=1.7):
    fig, ax = plt.subplots(figsize=(max(6, col_width * len(header)), 0.45 * (len(rows) + 2)))
    ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=header, loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    tb.scale(1, 1.5)
    tb.auto_set_column_width(col=list(range(len(header))))
    for (r, c), cell in tb.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1f4e79")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#eef3f8")
    if title:
        ax.set_title(title, fontweight="bold")
    save(fig, path)


# --------------------------------------------------------------------------- #
# 5. ROC and Precision-Recall curves
# --------------------------------------------------------------------------- #
def plot_roc_pr(run, out):
    y, probs = label_binarize(run["labels"], classes=[0, 1, 2]), run["probs"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for i, c in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y[:, i], probs[:, i])
        ax[0].plot(fpr, tpr, lw=2, color=COLORS[i], label=f"{NICE[c]} (AUC = {auc(fpr, tpr):.3f})")
        prec, rec, _ = precision_recall_curve(y[:, i], probs[:, i])
        ax[1].plot(rec, prec, lw=2, color=COLORS[i],
                   label=f"{NICE[c]} (AP = {average_precision_score(y[:, i], probs[:, i]):.3f})")
    macro = roc_auc_score(y, probs, average="macro")
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].set(title=f"ROC curves, one-vs-rest (macro AUC = {macro:.3f})",
              xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
    ax[1].set(title="Precision-Recall curves", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    ax[0].legend(loc="lower right")
    ax[1].legend(loc="lower left")
    save(fig, out / "roc_pr_curves.png")
    return macro


# --------------------------------------------------------------------------- #
# 6. Confidence analysis and error analysis
# --------------------------------------------------------------------------- #
def plot_confidence(run, out):
    conf = run["probs"].max(1)
    ok = run["labels"] == run["preds"]
    bins = np.linspace(conf.min() - 1e-6, 1.0, 21)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(conf[ok], bins=bins, alpha=0.7, label=f"Correct (n={ok.sum()})", color="#2ca02c")
    ax.hist(conf[~ok], bins=bins, alpha=0.8, label=f"Wrong (n={(~ok).sum()})", color="#d62728")
    ax.set(title="Prediction confidence: correct vs wrong", xlabel="Max softmax probability", ylabel="# test images")
    ax.legend()
    save(fig, out / "confidence_histogram.png")


def plot_misclassified(run, out, n=12):
    wrong = np.where(run["labels"] != run["preds"])[0]
    if len(wrong) == 0:
        print("  no misclassified images - skipping error grid")
        return
    wrong = wrong[np.argsort(-run["probs"][wrong, run["preds"][wrong]])][:n]   # most confident mistakes first
    cols = 4
    rows = (len(wrong) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows), squeeze=False)
    for a in axes.ravel():
        a.axis("off")
    for a, i in zip(axes.ravel(), wrong):
        img = Image.open(str(run["paths"][i])).convert("L").resize((224, 224))
        a.imshow(img, cmap="gray")
        a.set_title(f"True: {NICE[CLASS_NAMES[run['labels'][i]]]}\nPred: {NICE[CLASS_NAMES[run['preds'][i]]]} "
                    f"({run['probs'][i, run['preds'][i]]:.0%})", fontsize=9, color="#b00020")
    fig.suptitle("Most confident misclassifications (test set)", fontweight="bold")
    save(fig, out / "misclassified_examples.png")


# --------------------------------------------------------------------------- #
# 7. Grad-CAM figures (needs torch + dataset)
# --------------------------------------------------------------------------- #
def gradcam_figures(run, out):
    import torch
    from dataset_loader import ChestXrayDataset
    from gradcam_utils import compute_gradcam
    from model import ChestXrayDenseNet

    ckpt = torch.load(run["dir"] / "best_model.pth", map_location="cpu")
    model = ChestXrayDenseNet(pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    ds = ChestXrayDataset("./dataset/test", orient_weights="orientation_model.pth" if ckpt["orient"] else None,
                          cache=False)
    index = {str(p): i for i, (p, _) in enumerate(ds.samples)}
    labels, preds, probs, paths = run["labels"], run["preds"], run["probs"], run["paths"]

    def explain(i):
        x, _, _ = ds[index[str(paths[i])]]
        cam, _, _ = compute_gradcam(model, x.unsqueeze(0), target=int(preds[i]))
        return x[0].numpy(), cam

    # correct examples: 3 most confident per class
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for r in range(3):
        idx = np.where((labels == r) & (preds == r))[0]
        idx = idx[np.argsort(-probs[idx, r])][:3]
        for c in range(3):
            a = axes[r, c]
            a.axis("off")
            if c < len(idx):
                img, cam = explain(idx[c])
                a.imshow(img, cmap="gray")
                a.imshow(cam, cmap="jet", alpha=0.4)
                a.set_title(f"{NICE[CLASS_NAMES[r]]} ({probs[idx[c], r]:.0%})", fontsize=9)
    fig.suptitle("Grad-CAM on correctly classified test images (red = most influential)", fontweight="bold")
    save(fig, out / "gradcam_correct.png")

    # errors: original vs Grad-CAM
    wrong = np.where(labels != preds)[0]
    if len(wrong):
        wrong = wrong[np.argsort(-probs[wrong, preds[wrong]])][:6]
        fig, axes = plt.subplots(2, len(wrong), figsize=(3 * len(wrong), 6.4), squeeze=False)
        for c, i in enumerate(wrong):
            img, cam = explain(i)
            axes[0, c].imshow(img, cmap="gray")
            axes[0, c].set_title(f"True: {NICE[CLASS_NAMES[labels[i]]]}\nPred: {NICE[CLASS_NAMES[preds[i]]]}",
                                 fontsize=9, color="#b00020")
            axes[1, c].imshow(img, cmap="gray")
            axes[1, c].imshow(cam, cmap="jet", alpha=0.4)
            axes[0, c].axis("off")
            axes[1, c].axis("off")
        fig.suptitle("Misclassified images: input (top) and Grad-CAM of the predicted class (bottom)",
                     fontweight="bold")
        save(fig, out / "gradcam_errors.png")


# --------------------------------------------------------------------------- #
# 8. Comparison of all runs
# --------------------------------------------------------------------------- #
def compare_runs(runs, out):
    names = [label_of(r["name"]) for r in runs]
    short = [n.replace(" (full method)", "").replace("w/o ", "w/o\n") for n in names]
    x = np.arange(len(runs))

    # bar chart: best val acc / test acc / macro F1
    fig, ax = plt.subplots(figsize=(max(7, 2.2 * len(runs)), 4.8))
    series = [("Best validation acc", [r["m"]["best_val_acc"] for r in runs]),
              ("Test accuracy", [r["m"]["test_acc"] for r in runs]),
              ("Test macro-F1", [r["m"]["report"]["macro avg"]["f1-score"] * 100 for r in runs])]
    for k, (lab, vals) in enumerate(series):
        bars = ax.bar(x + (k - 1) * 0.26, vals, 0.26, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", fontsize=8)
    lo = min(min(v) for _, v in series)
    ax.set(xticks=x, xticklabels=short, ylabel="%", title="Model / experiment comparison",
           ylim=(max(0, lo - 8), 102))
    ax.legend(loc="lower right")
    save(fig, out / "comparison_bars.png")

    # overlay curves
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for k, r in enumerate(runs):
        ep = np.arange(1, len(r["hist"]["val_acc"]) + 1)
        ax[0].plot(ep, r["hist"]["val_acc"], "o-", color=COLORS[k % 6], label=names[k])
        ax[1].plot(ep, r["hist"]["val_loss"], "o-", color=COLORS[k % 6], label=names[k])
        ax[2].plot(ep, np.array(r["hist"]["train_acc"]) - np.array(r["hist"]["val_acc"]), "o-",
                   color=COLORS[k % 6], label=names[k])
    ax[0].set(title="Validation accuracy", xlabel="Epoch", ylabel="%")
    ax[1].set(title="Validation loss", xlabel="Epoch", ylabel="Loss")
    ax[2].set(title="Generalisation gap (train - val acc)", xlabel="Epoch", ylabel="% points")
    ax[2].axhline(0, color="black", lw=0.8)
    ax[0].legend(fontsize=8)
    save(fig, out / "comparison_curves.png")

    # table
    header = ["Experiment", "Orient.", "Augment.", "Pretrained", "Best val %", "Test % (95% CI)",
              "Macro-F1 %", "Pneu->Normal", "Epochs", "Time (min)"]
    rows = []
    for r in runs:
        c, m = r["m"]["config"], r["m"]
        rows.append([label_of(r["name"]), "no" if c["no_orient"] else "yes", "no" if c["no_augment"] else "yes",
                     "no" if c["no_pretrained"] else "yes", f"{m['best_val_acc']:.2f}",
                     f"{m['test_acc']:.2f} ({m['test_acc_ci95'][0]:.1f}-{m['test_acc_ci95'][1]:.1f})",
                     f"{m['report']['macro avg']['f1-score'] * 100:.2f}", m["pneumonia_as_normal"],
                     m["epochs_run"], f"{m['train_time_s'] / 60:.1f}"])
    render_table(header, rows, out / "comparison_table.png", "Experiment comparison", col_width=1.75)
    with open(out / "comparison_table.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default=None, help="run for the detailed figures (default: best val acc)")
    ap.add_argument("--no-gradcam", action="store_true")
    ap.add_argument("--extras", action="store_true",
                    help="also: overfitting report, PR curves, confidence, misclassified grid, run comparison")
    args = ap.parse_args()

    names = sorted(d.name for d in RUNS_DIR.iterdir() if (d / "metrics.json").exists()) if RUNS_DIR.exists() else []
    if not names:
        raise SystemExit("No finished runs found in runs/. Run train.py first.")
    runs = [load_run(n) for n in names]
    if "densenet121_full" in names:
        runs.sort(key=lambda r: r["name"] != "densenet121_full")
    main_run = next((r for r in runs if r["name"] == args.main), None) if args.main else \
        max(runs, key=lambda r: r["m"]["best_val_acc"])
    if main_run is None:
        raise SystemExit(f"Run '{args.main}' not found. Available: {names}")

    out = RESULTS_DIR / main_run["name"]
    print(f"Runs found: {names}\nMain run: {main_run['name']}\n")

    print("[1/5] training/validation accuracy + loss");   plot_accuracy_loss(main_run, out)
    print("[2/5] confusion matrix");                       plot_confusion(main_run, out)
    print("[3/5] per-class precision / recall / F1");      plot_per_class_metrics(main_run, out)
    print("[4/5] ROC curves (one-vs-rest)");               macro_auc = plot_roc(main_run, out)
    if not args.no_gradcam:
        print("[5/5] Grad-CAM")
        try:
            gradcam_figures(main_run, out)
        except Exception as e:
            print("  Grad-CAM skipped:", repr(e))
            traceback.print_exc()

    verdict = "not computed (use --extras)"
    if args.extras:
        print("[extras]")
        plot_training_curves(main_run, out)
        verdict = overfitting_analysis(main_run, out)
        plot_roc_pr(main_run, out)
        plot_confidence(main_run, out)
        plot_misclassified(main_run, out)
        compare_runs(runs, RESULTS_DIR / "comparison")

    m = main_run["m"]
    rep = m["report"]
    summary = (
        f"MAIN RUN: {main_run['name']}\n"
        f"Images train/val/test: {m['n_train']}/{m['n_val']}/{m['n_test']} | parameters: {m['n_params'] / 1e6:.2f}M\n"
        f"Best epoch: {m['best_epoch']} | best val acc: {m['best_val_acc']:.2f}% | best val loss: {m['best_val_loss']:.4f}\n"
        f"Test accuracy: {m['test_acc']:.2f}% (95% CI {m['test_acc_ci95'][0]:.2f}-{m['test_acc_ci95'][1]:.2f})\n"
        f"Test macro-F1: {rep['macro avg']['f1-score'] * 100:.2f}% | macro ROC-AUC: {macro_auc:.4f}\n"
        + "".join(f"  {NICE[c]}: precision {rep[c]['precision'] * 100:.2f}%  recall {rep[c]['recall'] * 100:.2f}%  "
                  f"F1 {rep[c]['f1-score'] * 100:.2f}%  ({int(rep[c]['support'])} images)\n" for c in CLASS_NAMES)
        + f"Pneumonia predicted as Normal: {m['pneumonia_as_normal']}\n"
        f"Overfitting verdict: {verdict}\n"
    )
    (out / "summary.txt").write_text(summary)
    print("\n" + summary)
    print(f"Figures are in {out}/")


if __name__ == "__main__":
    main()
