"""
Make the shared 70/15/15 train/dev/test split from labels.csv (CSCI 467 project).

  * stratified on original_class (12 classes), so every class shows up in each split
  * byte-identical images are kept in the same split so a duplicate can't leak into dev/test
  * refuses to overwrite an existing split: everyone must report numbers on the same one

Usage:
  python make_split.py
  python logreg_baseline.py --splits_dir splits --image_root garbage_classification_binary
"""

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

FIELDS = ["filename", "original_class", "label"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_csv", default="garbage_classification_binary/labels.csv")
    ap.add_argument("--image_root", default="garbage_classification_binary")
    ap.add_argument("--out_dir", default="splits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="overwrite an existing split")
    args = ap.parse_args()

    out = Path(args.out_dir)
    if not args.force and any((out / f"{n}.csv").exists() for n in ("train", "dev", "test")):
        raise SystemExit(f"{out}/ already has a split; pass --force to overwrite it")

    with open(args.labels_csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    # Group byte-identical images; each group is split as one unit
    groups = {}
    for r in rows:
        digest = hashlib.md5((Path(args.image_root) / r["filename"]).read_bytes()).hexdigest()
        groups.setdefault(digest, []).append(r)
    groups = list(groups.values())
    n_dup = sum(len(g) - 1 for g in groups)
    print(f"{len(rows)} images, {len(groups)} unique ({n_dup} duplicates kept with their copy)")

    idx = np.arange(len(groups))
    strat = np.array([g[0]["original_class"] for g in groups])
    tr, rest = train_test_split(idx, test_size=0.30, stratify=strat, random_state=args.seed)
    dev, te = train_test_split(rest, test_size=0.50, stratify=strat[rest], random_state=args.seed)

    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", tr), ("dev", dev), ("test", te)):
        part_rows = sorted((r for i in part for r in groups[i]), key=lambda r: r["filename"])
        with open(out / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(part_rows)
        labels = Counter(r["label"] for r in part_rows)
        print(f"{name}: {len(part_rows)} images  {dict(sorted(labels.items()))}")


if __name__ == "__main__":
    main()
