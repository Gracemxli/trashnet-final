"""
Robustness test: how do logistic regression and the CNN hold up when images look like they came
from a cheap camera (CSCI 467 project)?

Each image in --split is corrupted in one of six ways at three severities, then run through both
trained models unchanged. Nothing is tuned here: each model keeps its dev-tuned threshold from
clean images, and logistic regression is refit exactly as in logreg_baseline.py (same C, same
cached training features). Corruptions are applied at the image's original resolution, before
each model's own resizing, and are deterministic (noise is seeded per image).

  blur        Gaussian blur, sigma = 0.5% / 1% / 2% of the short side (out of focus)
  low_res     downsample to a short side of 96 / 48 / 24 px, then back up (low-resolution sensor)
  jpeg        JPEG quality 30 / 15 / 5 (compressed video stream)
  noise       Gaussian pixel noise, sigma = 10 / 25 / 50 on a 0-255 scale (sensor noise, low light)
  dark        brightness x0.6 / x0.4 / x0.2 (dim lighting)
  color_cast  red x(1+a), blue x(1-a), a = 0.1 / 0.2 / 0.35 (wrong white balance)

Usage (after logreg_baseline.py --final and cnn_finetune.py --name <run> --final):
  python degrade_eval.py --cnn_run runs/<run>
Writes degradation_results.json and .csv, figures/degradation.{pdf,png} (AP vs. severity)
and figures/degradation_examples.{pdf,png} (one image under every condition).
"""

import argparse
import csv
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cnn_finetune import build_model, eval_transform, get_device, make_loader, predict
from logreg_baseline import GRID, INK, MUTED, SERIES, extract_img, featurize, load_splits

LEVELS = {
    "blur": (0.005, 0.01, 0.02),
    "low_res": (96, 48, 24),
    "jpeg": (30, 15, 5),
    "noise": (10, 25, 50),
    "dark": (0.6, 0.4, 0.2),
    "color_cast": (0.1, 0.2, 0.35),
}
LEVEL_LABELS = {
    "blur": ("0.5%", "1%", "2%"),
    "low_res": ("96px", "48px", "24px"),
    "jpeg": ("q30", "q15", "q5"),
    "noise": ("σ10", "σ25", "σ50"),
    "dark": ("×0.6", "×0.4", "×0.2"),
    "color_cast": ("0.1", "0.2", "0.35"),
}
TITLES = {"blur": "Blur", "low_res": "Low resolution", "jpeg": "JPEG compression",
          "noise": "Sensor noise", "dark": "Dim lighting", "color_cast": "Color cast"}


class Degradation:
    """Callable (img, index) -> degraded RGB image. kind=None is the identity (clean images)."""

    def __init__(self, kind=None, level=0, seed=0):
        self.kind, self.level, self.seed = kind, level, seed

    @property
    def name(self):
        return "clean" if self.kind is None else f"{self.kind}_{self.level}"

    def __call__(self, img, i):
        if self.kind is None:
            return img
        v = LEVELS[self.kind][self.level - 1]
        w, h = img.size
        if self.kind == "blur":
            return img.filter(ImageFilter.GaussianBlur(radius=v * min(w, h)))
        if self.kind == "low_res":
            s = v / min(w, h)
            if s >= 1:
                return img
            small = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
            return small.resize((w, h), Image.BILINEAR)
        if self.kind == "jpeg":
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=v)
            return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        if self.kind == "noise":
            rng = np.random.default_rng([self.seed, i])
            a = np.asarray(img, dtype=np.float32) + rng.normal(0, v, (h, w, 3))
            return Image.fromarray(np.clip(a, 0, 255).round().astype(np.uint8))
        if self.kind == "dark":
            return ImageEnhance.Brightness(img).enhance(v)
        if self.kind == "color_cast":
            a = np.asarray(img, dtype=np.float32) * np.array([1 + v, 1.0, 1 - v], dtype=np.float32)
            return Image.fromarray(np.clip(a, 0, 255).round().astype(np.uint8))
        raise ValueError(self.kind)


CONDITIONS = [Degradation()] + [Degradation(k, lv) for k in LEVELS for lv in (1, 2, 3)]


def logreg_features(path, deg, i, size, bins):
    return extract_img(deg(Image.open(path).convert("RGB"), i), size, bins)


def metrics(y, prob, thr):
    pred = (prob >= thr).astype(int)
    p, r, _, _ = precision_recall_fscore_support(y, pred, labels=[1], zero_division=0)
    return {"ap": round(average_precision_score(y, prob), 4),
            "acc_0.5": round(accuracy_score(y, prob >= 0.5), 4),
            "rec_precision_tuned": round(float(p[0]), 4), "rec_recall_tuned": round(float(r[0]), 4)}


# ------------------------------------------------------------- figures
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
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_curves(rows, fig_dir):
    """AP vs. severity, one panel per corruption (3 x 2 grid, one report column wide), both models
    on a shared y-axis."""
    plt = setup_plt()
    by = {(r["model"], r["condition"]): r["ap"] for r in rows}
    models = list(dict.fromkeys(r["model"] for r in rows))
    lo = min(r["ap"] for r in rows)
    fig, axes = plt.subplots(3, 2, figsize=(3.4, 3.2), sharey=True)
    for ax, kind in zip(axes.flat, LEVELS):
        xs = range(4)
        for m, color in zip(models, SERIES):
            ys = [by[(m, "clean")]] + [by[(m, f"{kind}_{lv}")] for lv in (1, 2, 3)]
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=4, mec="white", mew=1, label=m)
        ax.set_xticks(list(xs), ["clean", *LEVEL_LABELS[kind]], fontsize=6.5)
        ax.set_xlim(-0.3, 3.3)
        ax.set_title(TITLES[kind], fontsize=8)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
        ax.set_ylim(min(0.5, lo - 0.02) - 0.02, 1.01)
    for ax in axes[:, 0]:
        ax.set_ylabel("AP", fontsize=7)
    axes[-1, 0].annotate("chance", (3.3, 0.5), xytext=(0, 2), textcoords="offset points",
                        ha="right", fontsize=6, color=MUTED)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=len(models),
               frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.8, w_pad=0.8)
    save(plt, fig, fig_dir, "degradation")


def plot_examples(path, fig_dir):
    """One image under every condition, as a figure for the report."""
    plt = setup_plt()
    img = Image.open(path).convert("RGB")
    fig, axes = plt.subplots(3, len(LEVELS) + 1, figsize=(7.0, 3.4))
    for row in range(3):
        for col in range(len(LEVELS) + 1):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(col > 0 or row == 0)
                s.set_color(GRID)
                s.set_linewidth(0.8)
            if col == 0:
                if row == 0:
                    ax.imshow(img)
                    ax.set_title("Clean", fontsize=7)
                continue
            kind = list(LEVELS)[col - 1]
            ax.imshow(Degradation(kind, row + 1)(img, 0))
            if row == 0:
                ax.set_title(TITLES[kind], fontsize=7)
            ax.set_xlabel(LEVEL_LABELS[kind][row], fontsize=6.5)
    fig.tight_layout()
    save(plt, fig, fig_dir, "degradation_examples")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn_run", required=True, help="folder written by cnn_finetune.py (runs/<name>)")
    ap.add_argument("--logreg_results", default="logreg_results.json")
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--splits_dir", default="splits")
    ap.add_argument("--image_root", default="garbage_classification_binary")
    ap.add_argument("--cache", default="features_cache.npz")
    ap.add_argument("--workers", type=int, default=0,
                    help="DataLoader workers for the CNN; 0 (load in the main process) avoids a hang "
                         "seen on macOS when torch workers are started next to joblib's process pool")
    ap.add_argument("--out", default="degradation_results")
    ap.add_argument("--fig_dir", default="figures")
    ap.add_argument("--example", default="garbage_classification_binary/recycling/plastic1.jpg",
                    help="image shown in degradation_examples")
    args = ap.parse_args()

    paths, orig, y, tr, dev, te = load_splits(args.splits_dir, args.image_root)
    idx = te if args.split == "test" else dev
    split_paths, y_s = [paths[i] for i in idx], y[idx]

    # Logistic regression, refit exactly as in logreg_baseline.py
    with open(args.logreg_results) as f:
        lr_res = json.load(f)
    cfg = lr_res["config"]
    X = featurize(paths, cfg["img_size"], cfg["hist_bins"], args.cache)
    logreg = make_pipeline(StandardScaler(),
                           LogisticRegression(C=lr_res["best_C"], max_iter=3000, random_state=cfg["seed"]))
    logreg.fit(X[tr], y[tr])
    lr_thr = lr_res["threshold"]

    # CNN from its saved checkpoint
    run = Path(args.cnn_run)
    ckpt = torch.load(run / "model.pt", map_location="cpu")
    with open(run / "results.json") as f:
        cnn_res = json.load(f)
    cnn_cfg, cnn_thr = ckpt["config"], cnn_res["threshold"]
    device = get_device()
    cnn, _, _ = build_model(cnn_cfg["arch"], pretrained=False)
    cnn.load_state_dict(ckpt["state_dict"])
    cnn.to(device)
    cnn_label = {"resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2"}[cnn_cfg["arch"]]
    print(f"Logistic regression (C={lr_res['best_C']}, thr={lr_thr}) vs. {cnn_label} "
          f"({run.name}, thr={cnn_thr}) on {args.split} ({len(idx)} images)")

    rows = []
    for deg in CONDITIONS:
        Xd = np.stack(Parallel(n_jobs=-1, batch_size=64)(
            delayed(logreg_features)(p, deg, i, cfg["img_size"], cfg["hist_bins"])
            for i, p in enumerate(split_paths)))
        p_lr = logreg.predict_proba(Xd)[:, 1]
        loader = make_loader(split_paths, y_s, eval_transform(cnn_cfg["img_size"]),
                             cnn_cfg["batch_size"], args.workers, degrade=deg)
        p_cnn = predict(cnn, loader, device)
        for model, prob, thr in (("Logistic regression", p_lr, lr_thr), (cnn_label, p_cnn, cnn_thr)):
            rows.append({"model": model, "condition": deg.name, "kind": deg.kind or "clean",
                         "level": deg.level, **metrics(y_s, prob, thr)})
        a, b = rows[-2], rows[-1]
        print(f"  {deg.name:<13} AP: logreg={a['ap']:.3f} cnn={b['ap']:.3f}   "
              f"acc@0.5: logreg={a['acc_0.5']:.3f} cnn={b['acc_0.5']:.3f}")

    # Sanity check: clean numbers must match the models' own reports
    split_key = "test" if args.split == "test" else "dev"
    for model, res in (("Logistic regression", lr_res), (cnn_label, cnn_res)):
        if split_key in res:
            clean = next(r for r in rows if r["model"] == model and r["condition"] == "clean")
            ref = res[split_key]["average_precision"]
            flag = "OK" if abs(clean["ap"] - ref) < 2e-3 else "MISMATCH"
            print(f"  clean AP check, {model}: {clean['ap']:.4f} vs reported {ref:.4f} [{flag}]")

    with open(f"{args.out}.json", "w") as f:
        json.dump({"split": args.split, "cnn_run": str(run), "levels": LEVELS, "results": rows}, f, indent=2)
    with open(f"{args.out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot_curves(rows, args.fig_dir)
    plot_examples(args.example, args.fig_dir)
    print(f"Saved {args.out}.json/.csv and {args.fig_dir}/degradation*.png")


if __name__ == "__main__":
    main()
