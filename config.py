"""Central configuration: local paths, signal constants, montage, classes and hyper-parameters.

Every other module imports from here, so nothing else needs to know where the data lives.
Paths are local (capstone/data, capstone/checkpoints, capstone/results); set SEIZURE_DATA_ROOT /
SEIZURE_CHECKPOINT_DIR / SEIZURE_RESULTS_DIR to point somewhere else (e.g. a larger disk).

Expected data layout (TUSZ, each recording = .edf + .csv_bi + .csv next to each other):

    <DATA_ROOT>/raw/train/...        raw TUSZ train split
    <DATA_ROOT>/raw/dev/...          raw TUSZ dev split
    <DATA_ROOT>/raw/eval/...         raw TUSZ eval split (held-out test)

and the preprocessing step writes the .npy tensors to:

    <DATA_ROOT>/processed/{train,dev,eval}/stage1/{0_bckg,1_seiz}/*.npy
    <DATA_ROOT>/processed/{train,dev,eval}/stage2/<seizure_class>/*.npy
"""
import os
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Paths (all local)
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("SEIZURE_DATA_ROOT", os.path.join(PROJECT_ROOT, "data"))

RAW_ROOT = os.path.join(DATA_ROOT, "raw")
RAW_TRAIN_DIR = os.path.join(RAW_ROOT, "train")
RAW_DEV_DIR = os.path.join(RAW_ROOT, "dev")
RAW_EVAL_DIR = os.path.join(RAW_ROOT, "eval")
RAW_TEST_DIR = RAW_EVAL_DIR          # the notebooks use "test" and "eval" for the same held-out split

PROCESSED_ROOT = os.path.join(DATA_ROOT, "processed")
STAGE1_TRAIN_DIR = os.path.join(PROCESSED_ROOT, "train", "stage1")
STAGE2_TRAIN_DIR = os.path.join(PROCESSED_ROOT, "train", "stage2")
STAGE1_DEV_DIR = os.path.join(PROCESSED_ROOT, "dev", "stage1")
STAGE2_DEV_DIR = os.path.join(PROCESSED_ROOT, "dev", "stage2")
STAGE1_EVAL_DIR = os.path.join(PROCESSED_ROOT, "eval", "stage1")
STAGE2_EVAL_DIR = os.path.join(PROCESSED_ROOT, "eval", "stage2")
EVAL_STAGE2_DIR = STAGE2_EVAL_DIR

CHECKPOINT_DIR = os.environ.get("SEIZURE_CHECKPOINT_DIR", os.path.join(PROJECT_ROOT, "checkpoints"))
RESULTS_DIR = os.environ.get("SEIZURE_RESULTS_DIR", os.path.join(PROJECT_ROOT, "results"))
for _d in (CHECKPOINT_DIR, RESULTS_DIR):
    os.makedirs(_d, exist_ok=True)

PRETRAINED_NPZ = os.path.join(CHECKPOINT_DIR, "R50+ViT-B_16.npz")
PRETRAINED_URL = "https://storage.googleapis.com/vit_models/imagenet21k/R50+ViT-B_16.npz"


def download_vit_weights(path=PRETRAINED_NPZ, url=PRETRAINED_URL):
    """Download the R50+ViT-B/16 ImageNet-21k weights once (needed by Stage 2 Mix-ViT)."""
    if os.path.exists(path) and os.path.getsize(path) > 100e6:
        print(f"Pretrained weights found at {path}")
        return
    import urllib.request
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    print("Downloading R50+ViT-B_16.npz weights (~400 MB)...")
    try:
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
        print("Download complete.")
    except Exception as e:
        print(f"WARNING: could not download the weights ({e}).")


# ---------------------------------------------------------------------------
# Signal constants, montage and classes
# ---------------------------------------------------------------------------
FS = 250
STAGE1_WINDOW_SEC = 2.0
STAGE2_WINDOW_SEC = 2.0
WINDOW_SIZE = 2.0

SEIZURE_CLASSES = ["fnsz", "gnsz", "spsz", "cpsz", "absz", "tnsz", "tcsz", "mysz"]
BINARY_CLASSES = ["0_bckg", "1_seiz"]

UNIVERSAL_BIPOLAR_PAIRS = [
    ('FP1', 'F7'), ('F7', 'T3'), ('T3', 'T5'), ('T5', 'O1'),
    ('FP2', 'F8'), ('F8', 'T4'), ('T4', 'T6'), ('T6', 'O2'),
    ('FP1', 'F3'), ('F3', 'C3'), ('C3', 'P3'), ('P3', 'O1'),
    ('FP2', 'F4'), ('F4', 'C4'), ('C4', 'P4'), ('P4', 'O2'),
    ('T3', 'C3'), ('C3', 'CZ'), ('CZ', 'C4'), ('C4', 'T4')
]
REGIONAL_CHAINS = [slice(0, 4), slice(4, 8), slice(8, 12), slice(12, 16), slice(16, 20)]

REQUIRED_ELECTRODES = [
    'FP1', 'FP2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
    'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'CZ'
]

GATE_IMG_SIZE = 224
STAGE2_IMG_SIZE = 224
GATE_THRESHOLD = 0.30
MAX_BCKG_CHUNKS_PER_FILE = 20
PERI_ICTAL_ADJACENCY_SEC = 6.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
GPU_BATCH = 32

# ---------------------------------------------------------------------------
# Stage 1 (gatekeeper CNN) hyper-parameters
# ---------------------------------------------------------------------------
STAGE1_CFG = dict(
    backbone="resnet18d",
    pretrained=True,
    pooling="catavgmax",
    dropout=0.3,
    epochs=15, batch_size=64,
    lr=3e-4, head_lr_mult=5.0, weight_decay=1e-2, warmup_epochs=1,
    label_smoothing=0.05,
    pos_weight="sqrt",
    ema_decay=0.999, grad_clip=2.0,
    spec_augment_p=0.5, spec_mask_max=20, hemi_swap_p=0.5,
    patience=5, seed=42,
)

# ---------------------------------------------------------------------------
# Stage 2 (Mix-ViT) recipes
# ---------------------------------------------------------------------------
# Recipe used by the 5-fold CV runs and by the model-selection experiments
# (the experiments override epochs / patience, see cross_validation.py).
STAGE2_CFG_CV = dict(
    epochs=15, batch_size=32,
    lr_pretrained=3e-5,
    lr_new=3e-4,
    weight_decay=5e-2, warmup_epochs=1,
    dropout=0.3, label_smoothing=0.1,
    class_weighting="sqrt_inv",
    max_weight_ratio=10.0,
    shape_loss_weight=0.1, mask_cls_weight=1.0, mask_bce_weight=1.0,
    mask_topk=0.2,
    load_vit_blocks=True,
    ema_decay=0.999, grad_clip=1.0,
    spec_augment_p=0.5, spec_mask_max=20, hemi_swap_p=0.5,
    patience=5, seed=42,
)

# Full Mix-ViT training recipe as used in the evaluation notebook / k-fold ("100-epoch" run).
STAGE2_CFG_FULL_100 = dict(
    epochs=100, batch_size=32,
    balanced_sampler=True, samples_per_epoch=24000,
    lr_pretrained=1.5e-4,
    lr_new=5e-4,
    weight_decay=1e-2, warmup_epochs=1,
    dropout=0.2, label_smoothing=0.05,
    class_weighting="none",
    max_weight_ratio=10.0,
    shape_loss_weight=0.0, mask_cls_weight=0.2, mask_bce_weight=0.2,
    mask_topk=0.2,
    load_vit_blocks=True,
    ema_decay=0.995, grad_clip=1.0,
    spec_augment_p=0.3, spec_mask_max=16, hemi_swap_p=0.5,
    patience=20, seed=42,
)

# Same recipe as in the "Mix-Vit-Full-Training" notebook (80 epochs, patience 30).
STAGE2_CFG_FULL_80 = dict(STAGE2_CFG_FULL_100, epochs=80, patience=30)

STAGE2_RECIPES = {
    "full_100": STAGE2_CFG_FULL_100,
    "full_80": STAGE2_CFG_FULL_80,
    "cv": STAGE2_CFG_CV,
}
STAGE2_CFG = STAGE2_CFG_FULL_100       # default recipe for `train-vit`

GATE_CALIB_CFG = dict(
    objective="f1",
    smooth_options=(1, 3, 5),
    thresholds=np.round(np.arange(0.05, 0.96, 0.01), 2).tolist(),
)
EVAL_CFG = dict(n_bootstrap=1000, tta_hemi_swap="auto")

# Operating points that the cascade evaluation falls back to when a calibration file is missing.
DEFAULT_TH_F2 = 0.78
DEFAULT_TH_F1 = 0.87
DEFAULT_SMOOTH_K = 5

# Final checkpoints written by the training steps
STAGE1_CKPT = os.path.join(CHECKPOINT_DIR, "stage1_gatekeeper.pth")
STAGE2_CKPT = os.path.join(CHECKPOINT_DIR, "stage2_vit.pth")

# Stage 2 windows of every split (pooled by the k-fold experiment)
STAGE2_DIRS_KFOLD = {"train": STAGE2_TRAIN_DIR, "dev": STAGE2_DEV_DIR, "eval": STAGE2_EVAL_DIR}
