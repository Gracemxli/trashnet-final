"""
Image grids of misclassified images for error analysis (CSCI 467 project).

Plots every error in an errors CSV (as written by logreg_baseline.py / cnn_finetune.py, i.e. dev
images misclassified at threshold 0.5), grouped by error type and sorted from most to least
confident. Each tile is numbered; the numbers, paths and probabilities are also written to
<out>.csv so the tiles can be looked up during the analysis.

Optionally compares against a second model:
  --other_errors    errors CSV of another model: each tile notes whether it got that image right
  --midterm_sample  the first N rows of the logistic regression dev_errors.csv (the random sample
                    hand-labeled for the midterm) are looked up in --preds (this model's
                    dev_preds.csv) to see which of those errors this model fixes

Usage:
  # final model's dev errors, compared with logistic regression
  python make_error_grid.py --errors runs/ft_u1_lr1e-4/dev_errors.csv \
      --other_errors dev_errors.csv --other_name LogReg \
      --midterm_sample dev_errors.csv --preds runs/ft_u1_lr1e-4/dev_preds.csv \
      --out figures/cnn_dev_errors
  # first 14 logistic regression errors per type (like the midterm figure)
  python make_error_grid.py --errors dev_errors.csv --max_per_group 14 --out figures/logreg_dev_errors
"""

import argparse
import csv
import math
import os

from PIL import Image

from logreg_baseline import GRID, INK, MUTED


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", required=True, help="errors CSV (path, original_class, label, prob_recycling, ...)")
    ap.add_argument("--out", required=True, help="output path without extension (writes .png, .pdf, .csv)")
    ap.add_argument("--cols", type=int, default=7)
    ap.add_argument("--max_per_group", type=int, default=None,
                    help="plot only the first N errors of each type, in file order (a random sample)")
    ap.add_argument("--other_errors", help="errors CSV of a second model, for comparison")
    ap.add_argument("--other_name", default="LogReg")
    ap.add_argument("--compact", action="store_true",
                    help="short captions (number, class, probability) for a figure in the report")
    ap.add_argument("--midterm_sample", help="logistic regression dev_errors.csv")
    ap.add_argument("--midterm_n", type=int, default=40)
    ap.add_argument("--preds", help="this model's dev_preds.csv (needed with --midterm_sample)")
    args = ap.parse_args()

    errors = read_csv(args.errors)
    other_wrong = {r["path"] for r in read_csv(args.other_errors)} if args.other_errors else None

    groups = []
    for label, title, reverse in (("trash", "Trash predicted as recycling", True),
                                  ("recycling", "Recycling predicted as trash", False)):
        g = [r for r in errors if r["label"] == label]
        if args.max_per_group:
            g = g[:args.max_per_group]
        g.sort(key=lambda r: float(r["prob_recycling"]), reverse=reverse)  # most confident first
        if g:
            groups.append((f"{title} ({len(g)})", g))

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "text.color": INK})
    rows = [math.ceil(len(g) / args.cols) for _, g in groups]
    tile = 7.0 / args.cols
    if args.compact:
        cap = 0.22
    else:
        cap = 0.45 if other_wrong is not None else 0.35  # caption height under each tile, inches
    title_h = 0.3
    heights = [nr * (tile + cap) + title_h for nr in rows]   # inches per group
    fig = plt.figure(figsize=(7.0, sum(heights)))
    subfigs = fig.subfigures(len(groups), 1, height_ratios=heights)
    subfigs = [subfigs] if len(groups) == 1 else subfigs
    table, n = [], 0
    for sf, (title, g), nr, h in zip(subfigs, groups, rows, heights):
        sf.suptitle(title, x=0.01, ha="left", fontsize=6.5 if args.compact else 8, fontweight="bold")
        axes = sf.subplots(nr, args.cols, squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, r in zip(axes.flat, g):
            n += 1
            ax.axis("on")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GRID)
                s.set_linewidth(0.8)
            img = Image.open(r["path"]).convert("RGB")
            img.thumbnail((256, 256))
            ax.imshow(img)
            p = float(r["prob_recycling"])
            caption = (f"#{n} {r['original_class']}\n{p:.2f}" if args.compact
                       else f"#{n} {r['original_class']}\np(recycling) = {p:.2f}")
            row = {"tile": n, "path": r["path"], "original_class": r["original_class"],
                   "label": r["label"], "prob_recycling": p}
            if other_wrong is not None:
                wrong = r["path"] in other_wrong
                if not args.compact:
                    caption += f"\n{args.other_name} {'also wrong' if wrong else 'right'}"
                row[f"{args.other_name}_wrong"] = wrong
            ax.set_xlabel(caption, fontsize=4.5 if args.compact else 6, color=INK, linespacing=1.1,
                          labelpad=1.5 if args.compact else 4)
            table.append(row)
        sf.subplots_adjust(left=0.01, right=0.99, top=1 - title_h / h, bottom=cap / h,
                           wspace=0.08, hspace=cap / tile)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    with open(f"{args.out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"Saved {n} errors to {args.out}.png/.pdf/.csv")
    if other_wrong is not None:
        both = sum(r[f"{args.other_name}_wrong"] for r in table)
        print(f"  {args.other_name} also gets {both} of these {n} wrong")

    # ---- does this model fix the errors hand-labeled in the midterm?
    if args.midterm_sample:
        if not args.preds:
            raise SystemExit("--midterm_sample needs --preds")
        prob = {r["path"]: float(r["prob_recycling"]) for r in read_csv(args.preds)}
        sample = read_csv(args.midterm_sample)[:args.midterm_n]
        out_rows = []
        for i, r in enumerate(sample, 1):
            p = prob[r["path"]]
            correct = (p >= 0.5) == (r["label"] == "recycling")
            out_rows.append({"sample_rank": i, "path": r["path"], "original_class": r["original_class"],
                             "label": r["label"], "logreg_prob": r["prob_recycling"],
                             "new_prob": round(p, 4), "new_model_correct": correct})
        path = f"{args.out}_midterm_sample.csv"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
            w.writeheader()
            w.writerows(out_rows)
        fixed = sum(r["new_model_correct"] for r in out_rows)
        print(f"  midterm sample: the new model gets {fixed} of the {len(out_rows)} hand-labeled "
              f"logistic regression errors right (threshold 0.5); details in {path}")
        for r in out_rows:
            if not r["new_model_correct"]:
                print(f"    still wrong: #{r['sample_rank']} {r['path']} ({r['original_class']}, "
                      f"p={r['new_prob']:.2f})")


if __name__ == "__main__":
    main()
