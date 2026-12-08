"""
Final-report comparison of logistic regression and the final CNN (CSCI 467 project).

  * refits logistic regression exactly as logreg_baseline.py did (same C, cached features) to get
    its dev/test probabilities, and evaluates it at the CNN's precision target too (threshold
    picked on dev), so both models can be compared at the same operating point
  * figures/pr_curve_final.{pdf,png}: test precision-recall curves for both models
  * figures/learning_curves.{pdf,png}: train vs. dev loss per epoch, with and without augmentation

Usage (after logreg_baseline.py --final and cnn_finetune.py --name <run> --final):
  python make_final_figures.py --cnn_run runs/ft_u1_lr1e-4 --noaug_run runs/ft_u2_noaug \
      --aug_run runs/ft_u2_lr1e-4
Writes final_comparison.json.
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from logreg_baseline import GRID, INK, MUTED, SERIES, featurize, load_splits, pick_threshold, report


def setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def save(plt, fig, fig_dir, name):
    os.makedirs(fig_dir, exist_ok=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"{name}.{ext}"), dpi=200)
    plt.close(fig)


def read_probs(path, expected_paths):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if [r["path"] for r in rows] != [str(p) for p in expected_paths]:
        raise SystemExit(f"{path} does not match the split")
    return np.array([float(r["prob_recycling"]) for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn_run", required=True)
    ap.add_argument("--aug_run", help="run with augmentation, for the learning-curve figure")
    ap.add_argument("--noaug_run", help="same run without augmentation, for the learning-curve figure")
    ap.add_argument("--logreg_results", default="logreg_results.json")
    ap.add_argument("--splits_dir", default="splits")
    ap.add_argument("--image_root", default="garbage_classification_binary")
    ap.add_argument("--cache", default="features_cache.npz")
    ap.add_argument("--fig_dir", default="figures")
    ap.add_argument("--out", default="final_comparison.json")
    args = ap.parse_args()

    paths, orig, y, tr, dev, te = load_splits(args.splits_dir, args.image_root)

    # Logistic regression, refit exactly as in logreg_baseline.py
    with open(args.logreg_results) as f:
        lr_res = json.load(f)
    cfg = lr_res["config"]
    X = featurize(paths, cfg["img_size"], cfg["hist_bins"], args.cache)
    logreg = make_pipeline(StandardScaler(),
                           LogisticRegression(C=lr_res["best_C"], max_iter=3000, random_state=cfg["seed"]))
    logreg.fit(X[tr], y[tr])
    lr_dev, lr_test = logreg.predict_proba(X[dev])[:, 1], logreg.predict_proba(X[te])[:, 1]
    assert abs(average_precision_score(y[te], lr_test) - lr_res["test"]["average_precision"]) < 2e-3

    # Final CNN
    run = Path(args.cnn_run)
    with open(run / "results.json") as f:
        cnn_res = json.load(f)
    cnn_test = read_probs(run / "test_preds.csv", [paths[i] for i in te])
    cnn_dev = read_probs(run / "dev_preds.csv", [paths[i] for i in dev])

    # Both models at both precision targets (thresholds always picked on dev)
    out = {}
    for target in sorted({0.90, cnn_res["target_precision"]}):
        for name, pd_, pt in (("logreg", lr_dev, lr_test), ("cnn", cnn_dev, cnn_test)):
            thr = pick_threshold(y[dev], pd_, target)
            out[f"{name}_p{round(target * 100)}"] = {"dev": report(y[dev], pd_, thr), "test": report(y[te], pt, thr)}
    out["test_ap"] = {"logreg": round(average_precision_score(y[te], lr_test), 4),
                      "cnn": round(average_precision_score(y[te], cnn_test), 4)}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.out}")
    for k, v in out.items():
        if k != "test_ap":
            t = v["test"]
            print(f"  {k:<12} thr={t['threshold']:.4f}  test acc={t['accuracy']:.3f}  "
                  f"recycling P={t['recycling_precision']:.3f} R={t['recycling_recall']:.3f}")

    # PR curves on test
    plt = setup_plt()
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    target = cnn_res["target_precision"]
    for (name, pd_, pt), color in zip((("Logistic regression", lr_dev, lr_test),
                                       ("ResNet-18 (fine-tuned)", cnn_dev, cnn_test)), SERIES):
        prec, rec, _ = precision_recall_curve(y[te], pt)
        ax.plot(rec, prec, color=color, lw=2, label=f"{name} (AP = {average_precision_score(y[te], pt):.3f})")
        r = report(y[te], pt, pick_threshold(y[dev], pd_, target))
        ax.plot(r["recycling_recall"], r["recycling_precision"], "o", ms=7, color=color,
                mec="white", mew=1.5, zorder=3)
    ax.plot([], [], "o", ms=7, color=MUTED, mec="white", mew=1.5,
            label=f"threshold for {target:.0%} dev precision")
    ax.axhline(target, color=MUTED, lw=1, ls="--")
    ax.set_xlabel("Recycling recall (test)")
    ax.set_ylabel("Recycling precision (test)")
    ax.set_ylim(0.5, 1.01)
    ax.grid(color=GRID, lw=0.5)
    ax.legend(frameon=False, loc="lower left", fontsize=7)
    save(plt, fig, args.fig_dir, "pr_curve_final")

    # Learning curves: train vs. dev loss with and without augmentation
    if args.aug_run and args.noaug_run:
        fig, axes = plt.subplots(1, 2, figsize=(3.3, 2.0), sharey=True)
        for ax, (title, rd) in zip(axes, (("With augmentation", args.aug_run),
                                          ("Without augmentation", args.noaug_run))):
            with open(Path(rd) / "results.json") as f:
                hist = json.load(f)["history"]
            xs = np.arange(1, len(hist) + 1)
            for key, label, color in (("train_loss", "Train", SERIES[0]), ("dev_loss", "Dev", SERIES[1])):
                ax.plot(xs, [h[key] for h in hist], color=color, lw=2, label=label)
            n_a = sum(h["stage"] == "A" for h in hist)
            ax.axvline(n_a + 0.5, color=MUTED, lw=0.8, ls=":")
            ax.set_title(title, fontsize=8)
            ax.set_xlabel("Epoch")
            ax.set_yscale("log")
            ax.grid(axis="y", color=GRID, lw=0.5)
        axes[0].set_ylabel("Log loss")
        axes[0].legend(frameon=False, fontsize=7, loc="lower left")
        save(plt, fig, args.fig_dir, "learning_curves")
    print(f"Saved figures to {args.fig_dir}/")


if __name__ == "__main__":
    main()
