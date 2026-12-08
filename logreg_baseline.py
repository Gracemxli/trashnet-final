"""
Logistic regression baseline for trash vs. recycling (CSCI 467 project).

Features: HSV color histogram (color) + HOG on grayscale (shape).
Pipeline follows the proposal:
  * 12 Kaggle classes -> binary {recycling=1, trash=0}
  * subsample clothes to 1,000 images to balance the classes
  * 70/15/15 train/dev/test split, stratified on the ORIGINAL class
  * tune C on dev, then tune the decision threshold on dev so that
    recycling precision >= --target_precision (trash in recycling is the costly error)
  * report accuracy, precision/recall/F1, and P/R across thresholds; majority baseline too

Usage:
  python logreg_baseline.py --splits_dir splits --image_root garbage_classification_binary
  (splits_dir holds the team's train.csv/dev.csv/test.csv with columns
   filename,original_class,label; filename is relative to image_root)
  Tune with dev-only runs, then add --final ONCE to also report test numbers.
  Writes logreg_results.json, dev_errors.csv (for error analysis) and figures/.

  python logreg_baseline.py --data_dir path/to/garbage_classification
  (data_dir should contain one subfolder per class: battery/, cardboard/, clothes/, ...;
   subsamples clothes and makes its own split)
"""

import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             precision_recall_curve, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RECYCLING = {"cardboard", "paper", "metal", "plastic",
             "brown-glass", "green-glass", "white-glass"}
TRASH = {"trash", "biological", "clothes", "shoes", "battery"}
ALL_CLASSES = RECYCLING | TRASH
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_NAMES = {0: "trash", 1: "recycling"}


# ---------------------------------------------------------------- data
ALIASES = {"batteries": "battery"}


def find_class_dirs(data_dir):
    """Find the folder for each of the 12 classes under data_dir.
    Errors if a class appears twice (e.g. data_dir contains both the original and
    the enhanced copy of the dataset) so the two versions never get mixed."""
    found = {}
    for root, dirs, _ in os.walk(data_dir):
        for d in dirs:
            cls = ALIASES.get(d.lower(), d.lower())
            if cls in ALL_CLASSES:
                if cls in found:
                    raise ValueError(
                        f"Found '{cls}' twice:\n  {found[cls]}\n  {Path(root) / d}\n"
                        "Point --data_dir at just ONE version of the dataset (the enhanced folder).")
                found[cls] = Path(root) / d
    missing = ALL_CLASSES - set(found)
    if missing:
        raise FileNotFoundError(f"Couldn't find class folders: {sorted(missing)}")
    return found


def load_paths(data_dir, clothes_cap, seed):
    rng = random.Random(seed)
    paths, orig = [], []
    for cls, folder in sorted(find_class_dirs(data_dir).items()):
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
        if cls == "clothes" and len(files) > clothes_cap:
            files = sorted(rng.sample(files, clothes_cap))
        paths += files
        orig += [cls] * len(files)
    y = np.array([1 if c in RECYCLING else 0 for c in orig])
    return paths, np.array(orig), y


def split(paths, orig, y, seed):
    """70/15/15, stratified on the original 12-way class."""
    idx = np.arange(len(paths))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=orig, random_state=seed)
    dev, te = train_test_split(rest, test_size=0.50, stratify=orig[rest], random_state=seed)
    return tr, dev, te


def load_splits(splits_dir, image_root):
    """Read the shared train/dev/test.csv files so everyone trains and evaluates on the same
    split. Classes come from the original_class column, not the filename (some filenames are
    stale, e.g. clothes*.jpg images that are actually shoes)."""
    paths, orig, y, idx = [], [], [], []
    for name in ("train", "dev", "test"):
        with open(Path(splits_dir) / f"{name}.csv", newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        start = len(paths)
        for r in rows:
            label = r["label"].strip().lower()
            if label not in ("trash", "recycling"):
                raise ValueError(f"{name}.csv: unknown label '{r['label']}' for {r['filename']}")
            paths.append(Path(image_root) / r["filename"])
            orig.append(r["original_class"].strip().lower())
            y.append(1 if label == "recycling" else 0)
        idx.append(np.arange(start, len(paths)))
    if len(set(paths)) != len(paths):
        raise ValueError("Some images appear more than once across train/dev/test")
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images not found, e.g. {missing[0]} "
                                "(is --image_root right?)")
    return paths, np.array(orig), np.array(y), *idx


# ------------------------------------------------------------ features
def extract(path, size, bins):
    return extract_img(Image.open(path), size, bins)


def extract_img(img, size, bins):
    """Features for an already-loaded PIL image (used by degrade_eval.py on degraded images)."""
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    # Color: per-channel HSV histogram, normalized so image size doesn't matter
    hsv = np.asarray(img.convert("HSV"))
    color = np.concatenate([
        np.histogram(hsv[..., c], bins=bins, range=(0, 256))[0] for c in range(3)
    ]).astype(np.float32)
    color /= color.sum() / 3
    # Shape: HOG on grayscale
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    shape = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                cells_per_block=(2, 2), block_norm="L2-Hys").astype(np.float32)
    return np.concatenate([color, shape])


def featurize(paths, size, bins, cache):
    if cache and os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        if list(d["paths"]) == [str(p) for p in paths]:
            print(f"Loaded cached features from {cache}")
            return d["X"]
    print(f"Extracting features for {len(paths)} images...")
    X = np.stack(Parallel(n_jobs=-1, batch_size=64)(
        delayed(extract)(p, size, bins) for p in paths))
    if cache:
        np.savez_compressed(cache, X=X, paths=np.array([str(p) for p in paths]))
    return X


# ------------------------------------------------------------- metrics
def report(y_true, prob, thresh):
    pred = (prob >= thresh).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_true, pred, labels=[0, 1], zero_division=0)
    return {
        "threshold": round(float(thresh), 4),
        "accuracy": round(accuracy_score(y_true, pred), 4),
        **{f"{LABEL_NAMES[k]}_{m}": round(float(v[k]), 4)
           for k in (0, 1) for m, v in (("precision", p), ("recall", r), ("f1", f))},
    }


def pick_threshold(y_dev, prob_dev, target):
    """Among thresholds with recycling precision >= target, take the one with the highest
    recycling recall (ties broken by higher precision)."""
    prec, rec, th = precision_recall_curve(y_dev, prob_dev)
    prec, rec = prec[:-1], rec[:-1]
    ok = np.where(prec >= target)[0]
    if len(ok) == 0:
        print(f"  ! No threshold reaches {target:.2f} recycling precision on dev; using max-precision threshold")
        return float(th[np.argmax(prec)])
    best = max(ok, key=lambda i: (rec[i], prec[i]))
    return float(th[best])


def threshold_table(y_true, prob, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    rows = []
    for t in thresholds:
        r = report(y_true, prob, t)
        rows.append({k: r[k] for k in ("threshold", "accuracy", "recycling_precision", "recycling_recall")})
    return rows


def evaluate(y_true, prob, thr, orig, majority):
    """All the numbers for one split: majority baseline, logistic regression at 0.5 and at the
    tuned threshold, a threshold sweep, and accuracy per original class."""
    per_class = {}
    for name, t in (("thr_0.5", 0.5), ("thr_tuned", thr)):
        pred = (prob >= t).astype(int)
        per_class[name] = {c: round(float((pred[orig == c] == y_true[orig == c]).mean()), 4)
                           for c in sorted(set(orig))}
    return {
        "majority": report(y_true, np.full(len(y_true), float(majority)), 0.5),
        "thr_0.5": report(y_true, prob, 0.5),
        "thr_tuned": report(y_true, prob, thr),
        "average_precision": round(average_precision_score(y_true, prob), 4),
        "threshold_sweep": threshold_table(y_true, prob),
        "per_class_accuracy": per_class,
    }


def print_row(name, r):
    print(f"  {name:<22} thr={r['threshold']:.3f}  acc={r['accuracy']:.3f}  "
          f"recycling P/R/F1={r['recycling_precision']:.3f}/{r['recycling_recall']:.3f}/{r['recycling_f1']:.3f}  "
          f"trash P/R/F1={r['trash_precision']:.3f}/{r['trash_recall']:.3f}/{r['trash_f1']:.3f}")


def print_split(name, r, target):
    print(f"\n{name.upper()}  (AP={r['average_precision']:.3f})")
    print_row("majority class", r["majority"])
    print_row("threshold 0.5", r["thr_0.5"])
    print_row(f"tuned (P>={target})", r["thr_tuned"])
    print("  threshold sweep:")
    for s in r["threshold_sweep"]:
        print(f"    thr={s['threshold']:.1f}  acc={s['accuracy']:.3f}  "
              f"recycling P={s['recycling_precision']:.3f}  R={s['recycling_recall']:.3f}")
    print("  accuracy by original class (thr 0.5 / tuned):")
    pc = r["per_class_accuracy"]
    for c, a in sorted(pc["thr_0.5"].items(), key=lambda kv: kv[1]):
        print(f"    {c:<12} {a:.3f} / {pc['thr_tuned'][c]:.3f}  ({'recycling' if c in RECYCLING else 'trash'})")


def save_dev_errors(path, paths, orig, y, prob, thr, seed):
    """Dev images misclassified at threshold 0.5, in random order, so reading the file top-down
    gives a random sample for the error analysis. 0.5 is used so both error types show up;
    pred_tuned shows what the deployed (tuned) threshold would have said."""
    wrong = np.random.default_rng(seed).permutation(np.where((prob >= 0.5).astype(int) != y)[0])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "original_class", "label", "prob_recycling", "pred_0.5", "pred_tuned"])
        for i in wrong:
            w.writerow([paths[i], orig[i], LABEL_NAMES[int(y[i])], round(float(prob[i]), 4),
                        LABEL_NAMES[int(prob[i] >= 0.5)], LABEL_NAMES[int(prob[i] >= thr)]])
    return len(wrong)


# ------------------------------------------------------------- figures
INK, MUTED, GRID = "#52514e", "#898781", "#e1e0d9"
SERIES = ("#2a78d6", "#eb6834")   # blue, orange


def save_figures(fig_dir, sweep, best_C, y_dev, p_dev, thr, target, test=None):
    """C sweep (train vs dev accuracy) and precision-recall curves for the report."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figures")
        return
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(fig_dir, f"{name}.{ext}"), dpi=200)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    Cs = [r["C"] for r in sweep]
    for (key, label), color in zip((("train_acc", "Train"), ("dev_acc", "Dev")), SERIES):
        ax.plot(Cs, [r[key] for r in sweep], color=color, lw=2, marker="o", ms=4,
                mec="white", mew=1, label=label)
    ax.axvline(best_C, color=MUTED, lw=1, ls="--")
    ax.annotate(f"chosen C = {best_C:g}", (best_C, 1), xycoords=("data", "axes fraction"),
                xytext=(3, -2), textcoords="offset points", va="top", fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("C (smaller = stronger regularization)")
    ax.set_ylabel("Accuracy")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "c_sweep")

    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    curves = [("Dev", y_dev, p_dev)] + ([("Test", *test)] if test else [])
    for (name, yt, pr), color in zip(curves, SERIES):
        prec, rec, _ = precision_recall_curve(yt, pr)
        ax.plot(rec, prec, color=color, lw=2,
                label=f"{name} (AP = {average_precision_score(yt, pr):.2f})")
        r = report(yt, pr, thr)
        ax.plot(r["recycling_recall"], r["recycling_precision"], "o", ms=7, color=color,
                mec="white", mew=1.5, zorder=3)
    ax.plot([], [], "o", ms=7, color=MUTED, mec="white", mew=1.5, label=f"tuned threshold ({thr:.2f})")
    ax.axhline(target, color=MUTED, lw=1, ls="--")
    ax.annotate(f"target precision {target:.2f}", (1, target), xycoords=("axes fraction", "data"),
                xytext=(0, 3), textcoords="offset points", ha="right", fontsize=7, color=INK)
    ax.set_xlabel("Recycling recall")
    ax.set_ylabel("Recycling precision")
    ax.set_ylim(0.5, 1.01)
    ax.grid(color=GRID, lw=0.5)
    ax.legend(frameon=False, loc="lower left")
    save(fig, "pr_curve")
    print(f"Saved figures to {fig_dir}/")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--splits_dir", help="folder with train.csv, dev.csv, test.csv")
    src.add_argument("--data_dir", help="folder with one subfolder per class")
    ap.add_argument("--image_root", default=".",
                    help="folder the CSV filenames are relative to (with --splits_dir)")
    ap.add_argument("--img_size", type=int, default=128)
    ap.add_argument("--hist_bins", type=int, default=32)
    ap.add_argument("--clothes_cap", type=int, default=1000)
    ap.add_argument("--target_precision", type=float, default=0.90,
                    help="min recycling precision when tuning the threshold on dev")
    ap.add_argument("--C_grid", type=float, nargs="+",
                    default=[0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 1.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default="features_cache.npz")
    ap.add_argument("--out", default="logreg_results.json")
    ap.add_argument("--errors_out", default="dev_errors.csv")
    ap.add_argument("--fig_dir", default="figures")
    ap.add_argument("--final", action="store_true",
                    help="also evaluate on test; do this once, after all tuning is finished")
    args = ap.parse_args()

    if args.splits_dir:
        paths, orig, y, tr, dev, te = load_splits(args.splits_dir, args.image_root)
    else:
        paths, orig, y = load_paths(args.data_dir, args.clothes_cap, args.seed)
        tr, dev, te = split(paths, orig, y, args.seed)
    print(f"{len(paths)} images: {int((y == 0).sum())} trash, {int((y == 1).sum())} recycling")
    print(f"Split: train={len(tr)} dev={len(dev)} test={len(te)}")

    X = featurize(paths, args.img_size, args.hist_bins, args.cache)
    print(f"Feature dim: {X.shape[1]}")

    # Majority-class baseline (most common label in train)
    maj = int(np.bincount(y[tr]).argmax())

    # Tune C on dev by average precision (threshold-independent; threshold is tuned separately)
    print("\nTuning C on dev:")
    best, sweep = None, []
    for C in args.C_grid:
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(C=C, max_iter=3000, random_state=args.seed))
        model.fit(X[tr], y[tr])
        p_dev = model.predict_proba(X[dev])[:, 1]
        apr = average_precision_score(y[dev], p_dev)
        sweep.append({"C": C, "train_acc": round(accuracy_score(y[tr], model.predict(X[tr])), 4),
                      "dev_acc": round(accuracy_score(y[dev], p_dev >= .5), 4), "dev_ap": round(apr, 4)})
        r = sweep[-1]
        print(f"  C={C:<7} train acc={r['train_acc']:.3f}  dev acc={r['dev_acc']:.3f}  dev AP={r['dev_ap']:.3f}")
        if best is None or apr > best[0]:
            best = (apr, C, model, p_dev)
    _, C, model, p_dev = best

    thr = pick_threshold(y[dev], p_dev, args.target_precision)
    print(f"Best C = {C}, tuned threshold = {thr:.3f}")

    results = {
        "config": vars(args),
        "n_images": len(paths), "n_train": len(tr), "n_dev": len(dev), "n_test": len(te),
        "feature_dim": int(X.shape[1]), "best_C": C, "threshold": round(thr, 4),
        "majority_label": LABEL_NAMES[maj],
        "C_sweep_dev": sweep,
        "dev": evaluate(y[dev], p_dev, thr, orig[dev], maj),
    }
    print_split("dev", results["dev"], args.target_precision)

    n_err = save_dev_errors(args.errors_out, [paths[i] for i in dev], orig[dev], y[dev], p_dev, thr, args.seed)
    print(f"\nSaved {n_err} dev errors (threshold 0.5, random order) to {args.errors_out}")

    test = None
    if args.final:
        p_test = model.predict_proba(X[te])[:, 1]
        results["test"] = evaluate(y[te], p_test, thr, orig[te], maj)
        print_split("test", results["test"], args.target_precision)
        test = (y[te], p_test)
    else:
        print("\nTest set not evaluated (add --final once tuning is finished)")

    save_figures(args.fig_dir, sweep, C, y[dev], p_dev, thr, args.target_precision, test)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()