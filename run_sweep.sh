#!/usr/bin/env bash
# Hyperparameter sweep for the CNN, on dev only (CSCI 467 final). ~1 min/epoch on an M-series Mac,
# so roughly 2-3 hours in total. Each run writes runs/<name>/ and one row of runs/sweep.csv.
# Pick the final run by dev AP in runs/sweep.csv, THEN evaluate it on test once:
#   python cnn_finetune.py --name <best run> --final
#   python degrade_eval.py --cnn_run runs/<best run>
set -euo pipefail
PY=${PY:-python}

# Pretrained features + linear layer only (the step between logistic regression and fine-tuning)
$PY cnn_finetune.py --name frozen        --unfreeze 0 --head_epochs 15 --no_augment

# How much of the backbone to fine-tune (1 = layer4, 2 = layer3-4, 5 = everything)
$PY cnn_finetune.py --name ft_u1_lr1e-4  --unfreeze 1 --lr 1e-4
$PY cnn_finetune.py --name ft_u2_lr1e-4  --unfreeze 2 --lr 1e-4
$PY cnn_finetune.py --name ft_u5_lr1e-4  --unfreeze 5 --lr 1e-4

# Learning rate
$PY cnn_finetune.py --name ft_u2_lr3e-5  --unfreeze 2 --lr 3e-5
$PY cnn_finetune.py --name ft_u2_lr3e-4  --unfreeze 2 --lr 3e-4

# Ablations: no augmentation; no ImageNet pretraining; a smaller, faster network
$PY cnn_finetune.py --name ft_u2_noaug   --unfreeze 2 --lr 1e-4 --no_augment
$PY cnn_finetune.py --name scratch       --scratch --head_epochs 0 --unfreeze 5 --lr 1e-3 --epochs 25 --patience 6
$PY cnn_finetune.py --name mobilenet_u2  --arch mobilenet_v2 --unfreeze 2 --lr 1e-4
