"""
Fine-tune an ImageNet-pretrained CNN for trash vs. recycling (CSCI 467 project, final method).

Two stages, on the same split and with the same metrics as logreg_baseline.py:
  A. backbone frozen, train only a new 1-logit output layer      (--head_epochs, --head_lr)
  B. unfreeze the last --unfreeze backbone stages and fine-tune   (--epochs, --lr, cosine decay)
     (--unfreeze 0 skips stage B: a linear classifier on frozen pretrained features)
The checkpoint with the best dev AP over both stages is kept (early stopping, --patience).
The decision threshold is then tuned on dev for >= --target_precision recycling precision,
exactly as for logistic regression. Training never touches the test set.

Usage:
  # one configuration per run; results go to runs/<name>/ and a row is added to runs/sweep.csv
  python cnn_finetune.py --name ft_l2_lr1e-4 --unfreeze 2 --lr 1e-4
  python cnn_finetune.py --name frozen --unfreeze 0 --head_epochs 10 --no_augment

  # after choosing the final run on dev, evaluate its saved checkpoint on test ONCE
  # (--target_precision re-picks the threshold on dev from dev_preds.csv first)
  python cnn_finetune.py --name ft_u1_lr1e-4 --final --target_precision 0.98

Writes runs/<name>/: model.pt, results.json (config, per-epoch history, dev [+ test] metrics,
inference time), dev_preds.csv (every dev image), dev_errors.csv (random-order errors at 0.5,
for error analysis) and, with --final, test_preds.csv.
"""

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, average_precision_score, log_loss
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from logreg_baseline import (LABEL_NAMES, evaluate, load_splits, pick_threshold,
                             print_split, save_dev_errors)

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- data
class ImageDataset(Dataset):
    """Images and binary labels (1 = recycling). `degrade(img, i)`, if given, is applied to the
    RGB image before the transform (used by degrade_eval.py)."""

    def __init__(self, paths, labels, transform, degrade=None):
        self.paths, self.labels = [str(p) for p in paths], np.asarray(labels, dtype=np.float32)
        self.transform, self.degrade = transform, degrade

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.degrade is not None:
            img = self.degrade(img, i)
        return self.transform(img), self.labels[i]


def eval_transform(size):
    """Resize the short side to size*256/224, then center-crop (standard ImageNet evaluation)."""
    return transforms.Compose([
        transforms.Resize(round(size * 256 / 224)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(size, augment):
    """Crop/zoom (close-ups and partial views), flip, small rotation, and brightness/contrast/color
    jitter (lighting). Blur, noise, JPEG and low resolution are deliberately NOT used here, so the
    degradation test measures robustness to corruptions the model never saw in training."""
    if not augment:
        return eval_transform(size)
    return transforms.Compose([
        transforms.Resize(round(size * 256 / 224)),
        transforms.RandomRotation(15),
        transforms.RandomResizedCrop(size, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def make_loader(paths, labels, transform, batch_size, workers, shuffle=False, degrade=None, seed=0,
                persistent=False):
    """persistent=True keeps worker processes alive between epochs (training/dev loaders only)."""
    return DataLoader(ImageDataset(paths, labels, transform, degrade), batch_size=batch_size,
                      shuffle=shuffle, num_workers=workers, persistent_workers=persistent and workers > 0,
                      generator=torch.Generator().manual_seed(seed))


# --------------------------------------------------------------- model
def build_model(arch, pretrained=True):
    """Pretrained backbone with a new 1-logit head. Returns (model, stages, head), where `stages`
    lists the backbone from input to output in 5 groups; --unfreeze k trains the last k of them."""
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 1)
        stages = [nn.ModuleList([m.conv1, m.bn1]), m.layer1, m.layer2, m.layer3, m.layer4]
        head = m.fc
    elif arch == "mobilenet_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.last_channel, 1)
        f = m.features
        stages = [f[0:2], f[2:4], f[4:7], f[7:14], f[14:]]
        head = m.classifier
    else:
        raise ValueError(f"unknown arch {arch}")
    return m, stages, head


def set_trainable(model, stages, head, k):
    """Train the head plus the last k stages; freeze everything else."""
    for p in model.parameters():
        p.requires_grad = False
    for module in [head] + list(stages[len(stages) - k:]):
        for p in module.parameters():
            p.requires_grad = True


def train_mode(model, stages, k):
    """model.train(), but frozen stages stay in eval mode so their BatchNorm statistics stay fixed."""
    model.train()
    for s in stages[:len(stages) - k]:
        s.eval()


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, loader, device):
    """p(recycling) for every image in the loader, in order."""
    model.eval()
    out = [torch.sigmoid(model(x.to(device)).squeeze(1)).cpu() for x, _ in loader]
    return torch.cat(out).numpy().astype(np.float64)


def train_epoch(model, loader, opt, sched, device, stages, k):
    train_mode(model, stages, k)
    loss_fn = nn.BCEWithLogitsLoss()
    total, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(x).squeeze(1)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        total += loss.item() * len(y)
        correct += ((logits > 0).float() == y).sum().item()
        n += len(y)
    return total / n, correct / n


def time_inference(model, device, size, n=50):
    """Forward-pass time only (no image loading/preprocessing): ms per image at batch size 1,
    and throughput at batch size 64, on CPU and on the training device."""
    out = {}
    for dev in dict.fromkeys(["cpu", device.type]):
        m = copy.deepcopy(model).to(dev).eval()
        sync = torch.mps.synchronize if dev == "mps" else (torch.cuda.synchronize if dev == "cuda" else (lambda: None))
        with torch.no_grad():
            for bs, iters in ((1, n), (64, 5)):
                x = torch.randn(bs, 3, size, size, device=dev)
                for _ in range(5):
                    m(x)
                sync()
                t = time.perf_counter()
                for _ in range(iters):
                    m(x)
                sync()
                sec = (time.perf_counter() - t) / iters
                if bs == 1:
                    out[f"{dev}_ms_per_image_batch1"] = round(1000 * sec, 2)
                else:
                    out[f"{dev}_images_per_sec_batch64"] = round(bs / sec, 1)
    return out


# ----------------------------------------------------------------- I/O
def save_preds(path, paths, orig, y, prob):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "original_class", "label", "prob_recycling"])
        for p, c, t, pr in zip(paths, orig, y, prob):
            w.writerow([p, c, LABEL_NAMES[int(t)], round(float(pr), 4)])


def update_sweep(sweep_csv, row):
    """One row per run name in runs/sweep.csv (re-running a name replaces its row)."""
    rows = []
    if sweep_csv.exists():
        with open(sweep_csv, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["name"] != row["name"]]
    rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(sweep_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- main
def load_dev_preds(path, dev_paths):
    """p(recycling) on dev from dev_preds.csv, checked to be in the same order as the split."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if [r["path"] for r in rows] != [str(p) for p in dev_paths]:
        raise SystemExit(f"{path} does not match the dev split")
    return np.array([float(r["prob_recycling"]) for r in rows])


def run_final(args, paths, orig, y, tr, dev, te, device):
    run_dir = Path(args.runs_dir) / args.name
    ckpt = torch.load(run_dir / "model.pt", map_location="cpu")
    cfg = ckpt["config"]
    with open(run_dir / "results.json") as f:
        results = json.load(f)
    if "test" in results and not args.force:
        raise SystemExit(f"{run_dir} was already evaluated on test; pass --force to redo it")
    model, _, _ = build_model(cfg["arch"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    maj = int(np.bincount(y[tr]).argmax())

    # Optionally re-pick the threshold for a different precision target, from the saved dev
    # predictions (still dev only; the model itself is unchanged)
    old_target = results.get("target_precision", cfg["target_precision"])
    target = args.target_precision if args.target_precision is not None else old_target
    if target != old_target:
        dev_paths = [paths[i] for i in dev]
        p_dev = load_dev_preds(run_dir / "dev_preds.csv", dev_paths)
        thr = pick_threshold(y[dev], p_dev, target)
        results.setdefault("thresholds_by_target", {})[str(old_target)] = results["threshold"]
        results["thresholds_by_target"][str(target)] = round(thr, 4)
        results["threshold"] = round(thr, 4)
        results["dev"] = evaluate(y[dev], p_dev, thr, orig[dev], maj)
        save_dev_errors(run_dir / "dev_errors.csv", dev_paths, orig[dev], y[dev], p_dev, thr, cfg["seed"])
        print(f"Precision target {old_target} -> {target}: dev threshold {thr:.4f}")
        print_split("dev", results["dev"], target)
    results["target_precision"] = target

    thr = results["threshold"]
    loader = make_loader([paths[i] for i in te], y[te], eval_transform(cfg["img_size"]),
                         cfg["batch_size"], args.workers)
    p_test = predict(model, loader, device)
    results["test"] = evaluate(y[te], p_test, thr, orig[te], maj)
    print_split("test", results["test"], target)
    save_preds(run_dir / "test_preds.csv", [paths[i] for i in te], orig[te], y[te], p_test)

    # Re-time inference now, with nothing else running (sweep-time numbers were noisy)
    results["inference"] = time_inference(model, device, cfg["img_size"], n=200)
    print(f"  inference: {results['inference']}")
    with open(run_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved test results to {run_dir}/results.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run name; outputs go to <runs_dir>/<name>/")
    ap.add_argument("--splits_dir", default="splits")
    ap.add_argument("--image_root", default="garbage_classification_binary")
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "mobilenet_v2"])
    ap.add_argument("--scratch", action="store_true", help="random init instead of ImageNet weights")
    ap.add_argument("--unfreeze", type=int, default=2,
                    help="backbone stages (of 5) to fine-tune in stage B; 0 = head only")
    ap.add_argument("--head_epochs", type=int, default=3, help="stage A epochs (head only)")
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=12, help="max stage B epochs")
    ap.add_argument("--lr", type=float, default=1e-4, help="stage B peak learning rate")
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=4,
                    help="stop stage B after this many epochs without a new best dev AP")
    ap.add_argument("--no_augment", dest="augment", action="store_false")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--target_precision", type=float, default=None,
                    help="min dev recycling precision for the threshold (default 0.90); with --final, "
                         "a new value re-picks the threshold from the saved dev predictions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--final", action="store_true",
                    help="evaluate the saved checkpoint of --name on test (no training); do this once")
    ap.add_argument("--force", action="store_true", help="with --final, allow re-evaluating on test")
    args = ap.parse_args()
    if args.target_precision is None and not args.final:
        args.target_precision = 0.90

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    paths, orig, y, tr, dev, te = load_splits(args.splits_dir, args.image_root)
    print(f"Device: {device}   train={len(tr)} dev={len(dev)} test={len(te)}")

    if args.final:
        return run_final(args, paths, orig, y, tr, dev, te, device)

    run_dir = Path(args.runs_dir) / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    model, stages, head = build_model(args.arch, pretrained=not args.scratch)
    model.to(device)

    train_loader = make_loader([paths[i] for i in tr], y[tr], train_transform(args.img_size, args.augment),
                               args.batch_size, args.workers, shuffle=True, seed=args.seed, persistent=True)
    dev_loader = make_loader([paths[i] for i in dev], y[dev], eval_transform(args.img_size),
                             args.batch_size, args.workers, persistent=True)

    history, best = [], {"dev_ap": -1.0}
    t_start = time.time()

    def end_epoch(stage, epoch, tr_loss, tr_acc):
        p = predict(model, dev_loader, device)
        h = {"stage": stage, "epoch": epoch, "train_loss": round(tr_loss, 4), "train_acc": round(tr_acc, 4),
             "dev_loss": round(log_loss(y[dev], p, labels=[0, 1]), 4),
             "dev_acc": round(accuracy_score(y[dev], p >= 0.5), 4),
             "dev_ap": round(average_precision_score(y[dev], p), 4),
             "minutes": round((time.time() - t_start) / 60, 1)}
        history.append(h)
        new_best = h["dev_ap"] > best["dev_ap"]
        if new_best:
            best.update(dev_ap=h["dev_ap"], stage=stage, epoch=epoch, p_dev=p,
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        print(f"  [{stage}] epoch {epoch:>2}  train loss={h['train_loss']:.3f} acc={h['train_acc']:.3f}  "
              f"dev loss={h['dev_loss']:.3f} acc={h['dev_acc']:.3f} AP={h['dev_ap']:.4f}"
              f"{'  *' if new_best else ''}  ({h['minutes']} min)")
        return new_best

    # Stage A: head only (backbone frozen, BatchNorm statistics fixed)
    if args.head_epochs > 0:
        print(f"\nStage A: training the output layer only ({args.head_epochs} epochs, lr={args.head_lr})")
        set_trainable(model, stages, head, 0)
        opt = torch.optim.AdamW(head.parameters(), lr=args.head_lr, weight_decay=args.weight_decay)
        for ep in range(1, args.head_epochs + 1):
            end_epoch("A", ep, *train_epoch(model, train_loader, opt, None, device, stages, 0))

    # Stage B: fine-tune head + last k stages, cosine-decayed learning rate, early stopping on dev AP
    k = args.unfreeze
    if k > 0 and args.epochs > 0:
        print(f"\nStage B: fine-tuning the last {k} of {len(stages)} stages "
              f"(up to {args.epochs} epochs, lr={args.lr}, patience={args.patience})")
        set_trainable(model, stages, head, k)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train_loader))
        since_best = 0
        for ep in range(1, args.epochs + 1):
            if end_epoch("B", ep, *train_epoch(model, train_loader, opt, sched, device, stages, k)):
                since_best = 0
            else:
                since_best += 1
                if since_best >= args.patience:
                    print(f"  early stop: no dev AP improvement in {args.patience} epochs")
                    break

    if "state" not in best:
        raise SystemExit("Nothing was trained: set --head_epochs and/or --unfreeze/--epochs above 0")
    train_minutes = round((time.time() - t_start) / 60, 1)

    # Best checkpoint -> threshold on dev -> dev metrics (test is only touched by --final)
    model.load_state_dict(best["state"])
    p_dev = best["p_dev"]
    thr = pick_threshold(y[dev], p_dev, args.target_precision)
    maj = int(np.bincount(y[tr]).argmax())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    results = {
        "config": vars(args),
        "device": str(device),
        "n_params": sum(p.numel() for p in model.parameters()),
        "n_trainable_params_last_stage": n_trainable,
        "best_stage": best["stage"], "best_epoch": best["epoch"],
        "train_minutes": train_minutes,
        "threshold": round(thr, 4),
        "history": history,
        "dev": evaluate(y[dev], p_dev, thr, orig[dev], maj),
        "inference": time_inference(model, device, args.img_size),
    }
    print(f"\nBest checkpoint: stage {best['stage']} epoch {best['epoch']} (dev AP {best['dev_ap']:.4f}); "
          f"tuned threshold = {thr:.3f}")
    print_split("dev", results["dev"], args.target_precision)
    print(f"  inference: {results['inference']}")

    torch.save({"config": vars(args), "state_dict": best["state"]}, run_dir / "model.pt")
    with open(run_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    dev_paths = [paths[i] for i in dev]
    save_preds(run_dir / "dev_preds.csv", dev_paths, orig[dev], y[dev], p_dev)
    n_err = save_dev_errors(run_dir / "dev_errors.csv", dev_paths, orig[dev], y[dev], p_dev, thr, args.seed)
    d = results["dev"]
    update_sweep(Path(args.runs_dir) / "sweep.csv", {
        "name": args.name, "arch": args.arch, "pretrained": not args.scratch, "unfreeze": k,
        "augment": args.augment, "head_epochs": args.head_epochs, "head_lr": args.head_lr,
        "lr": args.lr, "weight_decay": args.weight_decay,
        "best": f"{best['stage']}{best['epoch']}", "dev_ap": d["average_precision"],
        "dev_acc_0.5": d["thr_0.5"]["accuracy"], "threshold": round(thr, 4),
        "dev_rec_P_tuned": d["thr_tuned"]["recycling_precision"],
        "dev_rec_R_tuned": d["thr_tuned"]["recycling_recall"],
        "train_minutes": train_minutes,
    })
    print(f"\nSaved {run_dir}/ ({n_err} dev errors at 0.5) and updated {args.runs_dir}/sweep.csv")


if __name__ == "__main__":
    main()
