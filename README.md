# Two-Stage Cascaded EEG Seizure-Type Classification (TUSZ)

Stage 1 is a binary **gatekeeper CNN** (background vs. seizure, ResNet-18d on STFT images).
Stage 2 is a multi-class **Mix-ViT** (ResNetV2-50 + part grouping + ViT blocks, R50+ViT-B/16 ImageNet-21k weights) that
classifies the 8 TUSZ seizure types (`fnsz gnsz spsz cpsz absz tnsz tcsz mysz`) on 2 s windows of a 20-channel bipolar
montage, rendered as STFT / CWT / GASF regional images.

## Project structure

```
capstone/
├── config.py                          paths, montage, classes, all hyper-parameters
├── preprocessing/
│   ├── tensor_builders.py             GPU STFT / CWT / GASF image builders
│   ├── edf_preprocessor.py            raw EDF -> Stage 1 / Stage 2 .npy tensors
│   └── data_split.py               train / dev / eval must be patient-disjoint
├── models/
│   └── architectures.py               GatekeeperCNN + MixViT (normalized / legacy variants)
├── training/
│   ├── engine.py                      datasets, augmentations, EMA, resumable training loop
│   ├── train_cnn.py                   Stage 1 gatekeeper CNN
│   └── train_mixvit.py                Stage 2 Mix-ViT (100-epoch schedule, stopped at epoch 88)
├── calibration/
│   ├── gate_calibration_core.py       full-recording helpers, operating points, dev calibration
│   ├── calibrate_f1.py                F1-based gate calibration on dev
│   └── calibrate_f2.py                F2-based re-selection (from the saved dev table + eval predictions)
├── evaluation/
│   ├── metrics.py                     window / event metrics, bootstrap CIs
│   ├── cnn_evaluation.py              Stage 1 on raw eval recordings
│   └── vit_evaluation.py              Stage 2 + full cascade (single model, cv-v1, cv-v2)
├── experimentation/
│   ├── cv_core.py                     shared CV machinery (folds, run_cv, timm baselines, scoring)
│   ├── exp_mix_ce_only.py             model selection: Mix-ViT, cross-entropy only
│   ├── exp_mixvit_full.py             model selection: full Mix-ViT (CLS swap)
│   ├── exp_mixvit_no_cls.py           model selection: full Mix-ViT without CLS swap
│   ├── exp_swin_tiny.py               model selection: Swin-Tiny
│   ├── exp_deit_small.py              model selection: DeiT-Small
│   ├── exp_vit_r50.py                 model selection: plain R50+ViT-B/16
│   ├── cv_patientwise_mysz.py         5-fold CV, myoclonic patients forced into training
│   ├── cv_patientwise_rare_classes.py 5-fold CV, spsz + mysz + tnsz patients forced into training
│   └── kfold_pooled.py                10-fold CV on pooled train + dev + eval
├── checkpoints/                       model weights (not tracked)
├── results/                           metrics, predictions, operating points (not tracked)
├── data/                              raw/ and processed/ (not tracked)
├── requirements.txt
└── README.md
```

Dependencies only point downwards (`config` <- `preprocessing`/`models` <- `training`/`evaluation` <- `calibration` ...), there
are no circular imports. Every task file can be run on its own with `python -m <package>.<module>` from the project root.

## Data layout (set `SEIZURE_DATA_ROOT` to move it)

```
data/raw/{train,dev,eval}/...                          TUSZ .edf + .csv_bi + .csv
data/processed/{train,dev,eval}/{stage1,stage2}/...    created by edf_preprocessor
```

## Run order

```bash
pip install -r requirements.txt

python -m preprocessing.edf_preprocessor --splits train dev eval      # Step 1
python -m training.train_cnn                                          # Stage 1 CNN
python -m experimentation.exp_mix_ce_only                             # ViT model selection (6 scripts)
python -m experimentation.exp_mixvit_full
python -m experimentation.exp_mixvit_no_cls
python -m experimentation.exp_swin_tiny
python -m experimentation.exp_deit_small
python -m experimentation.exp_vit_r50
python -m training.train_mixvit                                       # Mix-ViT, stopped at epoch 88 (--stop-after 0 = full schedule)
python -m experimentation.cv_patientwise_mysz                         # mixvit_full_nocls, v1 folds
python -m experimentation.cv_patientwise_rare_classes                 # mixvit_full_nocls_v2, v2 folds
python -m calibration.calibrate_f1                                    # gate calibration (GPU pass over dev)
python -m evaluation.cnn_evaluation                                   # Stage 1 on raw eval recordings
python -m calibration.calibrate_f2                                    # F2 operating point (needs the two steps above)
python -m evaluation.vit_evaluation --model single                    # also: cv-v1, cv-v2
python -m experimentation.kfold_pooled                                # 10-fold CV on pooled data
```

Training is resumable: rerun the same command and it continues from `checkpoints/*_last.pth`.

## Mix-ViT variants (kept exactly as used in the experiments)

| Variant | Used by | Difference |
|---|---|---|
| `normalized` (default) | `train_mixvit`, `vit_evaluation --model single`, `kfold_pooled` | cosine-normalised grouping unit; mask selection over part tokens only (never swaps CLS) |
| `legacy` | `exp_*`, `cv_patientwise_*`, `vit_evaluation --model cv-v1/cv-v2` | original grouping unit; mask selection over all tokens (`no_cls_swap` optional) |

Parameters are identical but forward behaviour differs, so a checkpoint must be evaluated with the variant it was trained with.
Each entry point selects its variant automatically (`models.architectures.set_mixvit_variant`).
`training.engine.run_training(..., variant="v1")` (CNN, CV runs) vs `"v2"` (Mix-ViT full training) mirrors the two training-loop
behaviours of the original runs (per-epoch re-seeding and the resume rule).

## Data handling

* Every recording is resampled to 250 Hz (`resample_to_fs`) before windowing, in preprocessing and in the full-recording evaluation.
* Eval is used only for the final evaluation: early stopping and gate calibration use dev, the CV folds use train + dev.
  `preprocessing/data_split.py` verifies that train / dev / eval share no patient or recording before every evaluation.
* `kfold_pooled` pools train + dev + eval by design; never use its models for the held-out cascade evaluation.
