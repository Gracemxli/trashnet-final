# Trash or Recycling? Fine-Tuning a Pretrained CNN for Waste Sorting

CSCI 467 final project (Grace Li, Abby Moll, Mark McGuire).

Given a photo of a single waste item, predict whether it belongs in **recycling** or **trash**.
Because trash in the recycling bin contaminates a whole batch, each model predicts *recycling* only
above a threshold tuned on the dev set for a target recycling precision.

We compare three methods on the same fixed train/dev/test split:

| Method | Test accuracy | Test AP |
|---|---|---|
| Majority class | 50.3% | – |
| Logistic regression on HSV color histograms + HOG | 78.6% | 0.874 |
| ResNet-18 pretrained on ImageNet, fine-tuned (final model) | **98.7%** | **0.999** |

At a threshold tuned for 98% recycling precision on dev, the final model gets 98.3% precision and
99.1% recall on test. We also test robustness to simulated low-quality camera images.

## Repository layout

| Path | What it is |
|---|---|
| `make_split.py` | Makes the stratified 70/15/15 train/dev/test split from `labels.csv` |
| `logreg_baseline.py` | Majority baseline and logistic regression (features, C sweep, threshold, results) |
| `cnn_finetune.py` | Trains one CNN configuration (two-stage fine-tuning), or evaluates a saved one on test |
| `run_sweep.sh` | The 9 CNN runs used for hyperparameter selection on dev |
| `degrade_eval.py` | Simulated camera degradation test for both models |
| `make_final_figures.py` | Comparison of both models at both precision targets, PR curves, learning curves |
| `make_error_grid.py` | Image grids of misclassified dev images for error analysis |
| `garbage_classification_binary/labels.csv` | Our dataset: every image used, its original class, and its binary label |
| `splits/` | The fixed train/dev/test split used for every result |
| `logreg_results.json`, `dev_errors.csv` | Logistic regression results and its dev errors |
| `runs/<name>/` | One folder per CNN run: `results.json` (config, per-epoch history, dev/test metrics), predictions, dev errors |
| `runs/sweep.csv` | One row per CNN run (the hyperparameter table) |
| `final_comparison.json`, `degradation_results.*` | Final comparison and degradation results |
| `figures/` | All figures |

Model checkpoints (`runs/*/model.pt`, ~45 MB each) are not included; the commands below recreate them.

## Setup

Python 3.13. On an Apple-silicon Mac the CNN trains on the GPU (MPS); CUDA or CPU also work.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

We use the Kaggle dataset "Garbage Classification (12 classes) ENHANCED"
(https://www.kaggle.com/datasets/huberthamelin/garbage-classification-labels-corrections), an
enhanced version of https://www.kaggle.com/datasets/mostafaabla/garbage-classification.
We relabeled its 12 classes as binary:

- **recycling** = cardboard, paper, metal, plastic, brown-glass, green-glass, white-glass
- **trash** = trash, biological, clothes, shoes, battery

and randomly subsampled the clothes class to 1,000 images, giving 11,584 images
(5,838 recycling, 5,746 trash).

`garbage_classification_binary/labels.csv` lists every image we use (path, original class, binary
label). The scripts expect the images at `garbage_classification_binary/recycling/` and
`garbage_classification_binary/trash/`, with the file names in `labels.csv`.

**Download our exact image folder (143 MB):**
https://drive.google.com/file/d/1boKEuJyHriPH1wHnqZv3kRrZLRMypcuK/view?usp=sharing

Unzip it into the repository root so that `garbage_classification_binary/` contains `labels.csv`,
`recycling/`, and `trash/`:

```bash
unzip garbage_classification_binary.zip
```

## Reproducing every result

Run from the repository root, in this order. Approximate times are on an Apple M4.

```bash
# 0. The split is already in splits/. This regenerates it (refuses to overwrite unless --force):
python make_split.py --force

# 1. Majority baseline + logistic regression: C sweep on dev, threshold for 90% dev precision,
#    test evaluation. Writes logreg_results.json, dev_errors.csv, figures/c_sweep.*, figures/pr_curve.*
#    (features are cached in features_cache.npz after the first run)
python logreg_baseline.py --splits_dir splits --image_root garbage_classification_binary --final

# 2. CNN hyperparameter sweep on dev: 9 runs, writes runs/<name>/ and runs/sweep.csv (~2.5 h)
bash run_sweep.sh

# 3. Final model (chosen by dev AP): pick its threshold for 98% dev precision from its saved dev
#    predictions, then evaluate it on test once. Adds test results to runs/ft_u1_lr1e-4/results.json
python cnn_finetune.py --name ft_u1_lr1e-4 --final --target_precision 0.98

# 4. Simulated camera degradation test on test, both models (~4 min).
#    Writes degradation_results.*, figures/degradation.*, figures/degradation_examples.*
python degrade_eval.py --cnn_run runs/ft_u1_lr1e-4

# 5. Both models at both precision targets, test PR curves, learning curves.
#    Writes final_comparison.json, figures/pr_curve_final.*, figures/learning_curves.*
python make_final_figures.py --cnn_run runs/ft_u1_lr1e-4 \
    --aug_run runs/ft_u2_lr1e-4 --noaug_run runs/ft_u2_noaug

# 6. Error analysis grids of the final model's dev errors (compared with logistic regression and
#    with the 40 logistic regression errors analyzed in the midterm)
python make_error_grid.py --errors runs/ft_u1_lr1e-4/dev_errors.csv \
    --other_errors dev_errors.csv --other_name LogReg \
    --midterm_sample dev_errors.csv --preds runs/ft_u1_lr1e-4/dev_preds.csv \
    --out figures/cnn_dev_errors
python make_error_grid.py --errors runs/ft_u1_lr1e-4/dev_errors.csv --cols 13 --compact \
    --out figures/cnn_dev_errors_compact
```

### Where each result in the report comes from

| Report item | Source |
|---|---|
| Logistic regression C sweep (dev) | step 1, `logreg_results.json` → `C_sweep_dev` |
| CNN hyperparameter table (dev) | step 2, `runs/sweep.csv` |
| Learning curves with/without augmentation | step 5, `figures/learning_curves.pdf` |
| Main test results table (both models, both targets) | steps 1, 3, 5: `final_comparison.json`, `runs/ft_u1_lr1e-4/results.json` |
| Test precision–recall curves | step 5, `figures/pr_curve_final.pdf` |
| Per-class test accuracy | `logreg_results.json` and `runs/ft_u1_lr1e-4/results.json` → `per_class_accuracy` |
| Inference time | step 3, `runs/ft_u1_lr1e-4/results.json` → `inference` |
| Degradation figure and numbers | step 4, `figures/degradation.pdf`, `degradation_results.csv` |
| Error analysis figure and table | step 6, `figures/cnn_dev_errors_compact.*`, `figures/cnn_dev_errors.csv` |

### Notes

- All model selection and threshold tuning uses the dev set; the test set is only used by the
  `--final` steps.
- Logistic regression is deterministic. CNN training on Apple's GPU is not bit-for-bit
  reproducible, so re-running the sweep gives slightly different numbers.
