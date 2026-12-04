"""Shared machinery of all cross-validation experiments: patient-wise folds (v1 / v2), `run_cv`, timm baselines, out-of-fold scoring.

The experiment scripts in this folder are thin wrappers around `run_cv_preset` / `score_models`.
All CV runs use the "legacy" Mix-ViT implementation (see models/architectures.py).  Out-of-fold predictions go to
results/oof_<name>_f<fold>.npz and fold checkpoints to checkpoints/cv_<name>_f<fold>_best_weights.pth."""
import os
import glob
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from config import (CHECKPOINT_DIR,
    DEVICE,
    RESULTS_DIR,
    SEIZURE_CLASSES,
    STAGE2_CFG_CV,
    STAGE2_DEV_DIR,
    STAGE2_IMG_SIZE,
    STAGE2_TRAIN_DIR,
    download_vit_weights)
from models.architectures import build_mixvit, set_mixvit_variant, set_no_cls_swap
from training.engine import LOADER_KW, NpyTensorDataset, run_training
from training.train_mixvit import predict_stage2, stage2_class_weights


CLASSES = sorted(SEIZURE_CLASSES)     # absz, cpsz, fnsz, gnsz, mysz, spsz, tcsz, tnsz
K, SEED = 5, 42
CAP = 300   # max training windows per (patient, class); lower = faster, higher = more data per patient
RELIABLE_MIN_PATIENTS = 10
IN_CHANS, IMG_HW = 3, (STAGE2_IMG_SIZE, STAGE2_IMG_SIZE)     # Stage 2 tensors are (3, 224, 224)

def build_folds_v1():
    """v1 folds: patients with myoclonic (mysz) windows are always trained on, never validated."""
    CLASSES = sorted(SEIZURE_CLASSES)     # absz, cpsz, fnsz, gnsz, mysz, spsz, tcsz, tnsz
    K, SEED = 5, 42

    rows = []
    for root in [STAGE2_TRAIN_DIR, STAGE2_DEV_DIR]:
        for cls in sorted(os.listdir(root)):
            cdir = os.path.join(root, cls)
            if not os.path.isdir(cdir) or cls not in CLASSES:
                continue
            for f in os.listdir(cdir):
                if f.endswith(".npy"):
                    rows.append((os.path.join(cdir, f), cls, CLASSES.index(cls), f.split("_")[0]))
    df = pd.DataFrame(rows, columns=["path", "cls", "y", "pat"])
    print(f"{len(df)} windows, {df.pat.nunique()} patients")

    # patients that have mysz windows cannot be validated meaningfully -> always train on them
    mysz_pats = set(df[df.cls == "mysz"].pat)
    forced_df = df[df.pat.isin(mysz_pats)].reset_index(drop=True)
    cv_df = df[~df.pat.isin(mysz_pats)].reset_index(drop=True)
    print(f"forced into training (mysz patients): {sorted(mysz_pats)}  ({len(forced_df)} windows)")

    sgkf = StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=SEED)
    cv_df["fold"] = -1
    for f, (_, va_idx) in enumerate(sgkf.split(cv_df, cv_df.y, groups=cv_df.pat)):
        cv_df.loc[va_idx, "fold"] = f

    assert cv_df.groupby("pat").fold.nunique().max() == 1, "a patient ended up in two folds"
    print("\nPatients per class per validation fold:")
    print(cv_df.groupby(["cls", "fold"]).pat.nunique().unstack(fill_value=0))
    print("\nWindows per class per validation fold:")
    print(cv_df.groupby(["cls", "fold"]).size().unstack(fill_value=0))

    cv_df.to_csv(os.path.join(RESULTS_DIR, "cv_folds.csv"), index=False)   # reuse this assignment for every model
    forced_df.to_csv(os.path.join(RESULTS_DIR, "cv_forced_train.csv"), index=False)
    return cv_df, forced_df, set()

def build_folds_v2():
    """v2 folds: patients of the rare classes mysz, spsz and tnsz are always trained on, never validated."""
    CLASSES = sorted(SEIZURE_CLASSES)     # absz, cpsz, fnsz, gnsz, mysz, spsz, tcsz, tnsz
    K, SEED = 5, 42
    FOLD_VERSION = "v2"                   # suffix for result names, so earlier (v1) results are never reused or overwritten

    # classes whose patients are always trained on and never validated
    TRAIN_ONLY_CLASSES = ["mysz", "spsz", "tnsz"]
    SPLIT_EXCLUDE_CLASSES = ["mysz"]      # excluded BEFORE the split, exactly as in the earlier runs (keeps the folds identical)

    rows = []
    for root in [STAGE2_TRAIN_DIR, STAGE2_DEV_DIR]:
        for cls in sorted(os.listdir(root)):
            cdir = os.path.join(root, cls)
            if not os.path.isdir(cdir) or cls not in CLASSES:
                continue
            for f in os.listdir(cdir):
                if f.endswith(".npy"):
                    rows.append((os.path.join(cdir, f), cls, CLASSES.index(cls), f.split("_")[0]))
    df = pd.DataFrame(rows, columns=["path", "cls", "y", "pat"])
    print(f"{len(df)} windows, {df.pat.nunique()} patients")

    # --- step 1: same split as the earlier runs (only the mysz patient is kept out of the split) ---
    excl_pats = set(df[df.cls.isin(SPLIT_EXCLUDE_CLASSES)].pat)
    forced_df = df[df.pat.isin(excl_pats)].reset_index(drop=True)
    cv_df = df[~df.pat.isin(excl_pats)].reset_index(drop=True)

    sgkf = StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=SEED)
    cv_df["fold"] = -1
    for f, (_, va_idx) in enumerate(sgkf.split(cv_df, cv_df.y, groups=cv_df.pat)):
        cv_df.loc[va_idx, "fold"] = f
    assert cv_df.groupby("pat").fold.nunique().max() == 1, "a patient ended up in two folds"

    print("\nSame split as the earlier runs - patients per class per validation fold:")
    print(cv_df.groupby(["cls", "fold"]).pat.nunique().unstack(fill_value=0))

    # --- step 2: move the remaining train-only classes' patients out of validation ---
    move_pats = set(cv_df[cv_df.cls.isin(TRAIN_ONLY_CLASSES)].pat)
    moved = cv_df[cv_df.pat.isin(move_pats)].drop(columns="fold")
    print(f"\nmoved to always-train: {len(move_pats)} patients, {len(moved)} windows")
    print("their windows by class (other classes from these patients also leave validation):")
    print(moved.cls.value_counts().to_string())

    forced_df = pd.concat([forced_df, moved], ignore_index=True)
    cv_df = cv_df[~cv_df.pat.isin(move_pats)].reset_index(drop=True)
    TRAIN_ONLY_PATS = excl_pats | move_pats          # used in Part 7b to re-score older results on identical patients

    # --- checks ---
    assert not (set(cv_df.cls) & set(TRAIN_ONLY_CLASSES)), "a train-only class is still in validation"
    assert cv_df.groupby("pat").fold.nunique().max() == 1
    assert not (set(cv_df.pat) & set(forced_df.pat)), "a patient is both in validation and forced into training"

    print("\nFinal validation folds - patients per class per fold:")
    print(cv_df.groupby(["cls", "fold"]).pat.nunique().unstack(fill_value=0))
    print("\nFinal validation folds - windows per class per fold:")
    print(cv_df.groupby(["cls", "fold"]).size().unstack(fill_value=0))
    print("\nAlways-in-training patients per class (in every fold):")
    print(forced_df.groupby("cls").pat.nunique().to_string())

    cv_df.to_csv(os.path.join(RESULTS_DIR, f"cv_folds_{FOLD_VERSION}.csv"), index=False)
    forced_df.to_csv(os.path.join(RESULTS_DIR, f"cv_forced_train_{FOLD_VERSION}.csv"), index=False)
    return cv_df, forced_df, TRAIN_ONLY_PATS

class ListDataset(NpyTensorDataset):
    """Same as NpyTensorDataset (reads .npy tensors) but built from explicit path/label lists."""
    def __init__(self, paths, ys, classes):
        self.classes = list(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples = [(p, int(y)) for p, y in zip(paths, ys)]
        self.targets = np.array([y for _, y in self.samples], dtype=np.int64)

def cap_per_patient_class(d, cap, seed=0):
    d = d.sample(frac=1.0, random_state=seed)
    return d[d.groupby(["pat", "cls"]).cumcount() < cap]

def eval_present(model, loader):
    """Dev metric used for checkpoint selection: macro-F1 over classes present in the validation fold."""
    p, y = predict_stage2(model, loader)
    pred = p.argmax(1)
    present = np.unique(y)
    return {"f1_score": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y, pred))}

class TimmClassifier(nn.Module):
    """Any timm image model with an N-class head. Interface matches MixViT (model(x) -> (logits, None))."""
    def __init__(self, arch, num_classes, in_chans, img_hw, dropout=0.3, drop_path=0.1, pretrained=True):
        super().__init__()
        kw = dict(pretrained=pretrained, num_classes=num_classes, in_chans=in_chans, drop_rate=dropout)
        if drop_path is not None: kw["drop_path_rate"] = drop_path
        if tuple(img_hw) != (224, 224): kw["img_size"] = tuple(img_hw)
        self.net = timm.create_model(arch, **kw)
        pc = getattr(self.net, "pretrained_cfg", {}) or {}
        mean, std = pc.get("mean", (0.5,) * 3), pc.get("std", (0.5,) * 3)
        mean = torch.tensor(mean, dtype=torch.float32)
        std = torch.tensor(std, dtype=torch.float32)
        if in_chans != len(mean):                       # e.g. 1-channel input: use the average statistics
            mean, std = mean.mean().repeat(in_chans), std.mean().repeat(in_chans)
        self.register_buffer("mean", mean.view(1, -1, 1, 1))
        self.register_buffer("std", std.view(1, -1, 1, 1))
        self.class_weights, self.label_smoothing = None, 0.0

    def set_class_weights(self, w): self.class_weights = w

    def forward(self, x, labels=None):                  # x in [0, 1]
        return self.net((x - self.mean) / self.std), None

    def param_groups(self):
        """(pretrained backbone, new head). Position tables are renamed so make_optimizer applies no weight decay to them."""
        head = {id(p) for p in self.net.get_classifier().parameters()}
        pre, new = [], []
        for n, p in self.named_parameters():
            if any(k in n for k in ("pos_embed", "relative_position_bias", "cls_token", "register_tokens")):
                n = n + ".position_embeddings"
            (new if id(p) in head else pre).append((n, p))
        return pre, new

def build_model(cfg):
    if cfg.get("arch"):
        return TimmClassifier(cfg["arch"], len(CLASSES), IN_CHANS, IMG_HW,
                              dropout=cfg["dropout"], drop_path=cfg.get("drop_path", 0.1))
    return build_mixvit(len(CLASSES), cfg)

def make_loss_step(cfg):
    if cfg.get("arch"):
        def loss_step(m, x, y):
            logits, _ = m(x)
            loss = F.cross_entropy(logits.float(), y, weight=m.class_weights, label_smoothing=m.label_smoothing)
            return loss, {"ce": loss.detach()}
        return loss_step
    def loss_step(m, x, y):
        ce, mce, bce, logits, assign = m(x, labels=y)
        return m.compute_loss(ce, mce, bce, assign, shape_loss_weight=cfg["shape_loss_weight"],
                              mask_cls_weight=cfg["mask_cls_weight"], mask_weight=cfg["mask_bce_weight"])
    return loss_step

def run_cv(name, cfg, cv_df, forced_df, cap=CAP, folds=None, keep_ckpts=False):
    """Train `name` on every fold (patient-wise CV; `forced_df` patients are always in training) and save out-of-fold predictions."""
    set_mixvit_variant("legacy")
    download_vit_weights()
    folds = range(K) if folds is None else folds
    set_no_cls_swap(cfg.get("no_cls_swap", False))
    for f in folds:
        oof_path = os.path.join(RESULTS_DIR, f"oof_{name}_f{f}.npz")
        if os.path.exists(oof_path):
            print(f"[{name}] fold {f}: already done, skipping"); continue

        tr = pd.concat([cv_df[cv_df.fold != f], forced_df], ignore_index=True)
        tr = cap_per_patient_class(tr, cap, seed=SEED)
        va = cv_df[cv_df.fold == f]
        tr_ds = ListDataset(tr.path.values, tr.y.values, CLASSES)
        va_ds = ListDataset(va.path.values, va.y.values, CLASSES)
        print(f"\n[{name}] fold {f}: train {len(tr_ds)} windows / {tr.pat.nunique()} patients | "
              f"val {len(va_ds)} windows / {va.pat.nunique()} patients")

        model = build_model(cfg)
        w = stage2_class_weights(tr_ds.targets, len(CLASSES), cfg["class_weighting"], cfg["max_weight_ratio"])
        model.set_class_weights(w.to(DEVICE))
        model.label_smoothing = cfg["label_smoothing"]

        pre, new = model.param_groups()
        print(f"  pretrained params: {sum(p.numel() for _, p in pre)/1e6:.1f}M @ lr {cfg['lr_pretrained']} | "
              f"new params: {sum(p.numel() for _, p in new)/1e6:.1f}M @ lr {cfg['lr_new']}")
        groups = [(pre, cfg["lr_pretrained"]), (new, cfg["lr_new"])] if pre else [(new, cfg["lr_new"])]
        tag = f"cv_{name}_f{f}"
        best, _, _ = run_training(tag, model, tr_ds, va_ds, cfg, make_loss_step(cfg), eval_present,
                                  select_key="f1_score", param_groups=groups, variant="v1")

        p, y = predict_stage2(best, DataLoader(va_ds, batch_size=cfg["batch_size"] * 2, **LOADER_KW))
        np.savez(oof_path, p=p, y=y, pat=va.pat.values, fold=np.full(len(y), f))
        print(f"[{name}] fold {f}: saved {oof_path}")

        if not keep_ckpts:
            for suf in ("_last.pth", "_best_weights.pth"):
                fp = os.path.join(CHECKPOINT_DIR, tag + suf)
                if os.path.exists(fp): os.remove(fp)
        del model, best
        if torch.cuda.is_available(): torch.cuda.empty_cache()

RELIABLE_MIN_PATIENTS = 10

def load_oof(name):
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, f"oof_{name}_f*.npz")))
    if not files:
        return None
    d = [np.load(f, allow_pickle=True) for f in files]
    return (np.concatenate([x["p"] for x in d]), np.concatenate([x["y"] for x in d]),
            np.concatenate([x["pat"] for x in d]), np.concatenate([x["fold"] for x in d]), len(files))

def report_oof(name, verbose=True, exclude_pats=None):
    """exclude_pats: drop these patients' windows before scoring (used to re-score older v1 results on the v2 patients)."""
    out = load_oof(name)
    if out is None:
        print(f"{name}: no out-of-fold files yet"); return None
    P, Y, PAT, FOLD, n_folds = out
    if exclude_pats:
        keep = ~np.isin(PAT, list(exclude_pats))
        P, Y, PAT, FOLD = P[keep], Y[keep], PAT[keep], FOLD[keep]
    pred = P.argmax(1)
    present = np.unique(Y)
    pr, rc, f1, sup = precision_recall_fscore_support(Y, pred, labels=present, zero_division=0)
    rows = []
    for j, i in enumerate(present):
        yb = (Y == i).astype(int)
        auc = roc_auc_score(yb, P[:, i]) if 0 < yb.sum() < len(yb) else np.nan
        rows.append(dict(cls=CLASSES[i], patients=len(set(PAT[Y == i])), windows=int(sup[j]),
                         precision=pr[j], recall=rc[j], f1=f1[j], auc=auc))
    t = pd.DataFrame(rows).set_index("cls")
    reliable = t.patients >= RELIABLE_MIN_PATIENTS
    fold_f1 = [f1_score(Y[FOLD == f], pred[FOLD == f], labels=np.unique(Y[FOLD == f]),
                        average="macro", zero_division=0) for f in sorted(set(FOLD))]
    summ = dict(model=name, folds_done=n_folds,
                macroF1_reliable=t.f1[reliable].mean(), macroF1_all_present=t.f1.mean(),
                fold_macroF1_mean=np.mean(fold_f1), fold_macroF1_std=np.std(fold_f1),
                accuracy=(pred == Y).mean())
    if verbose:
        print("=" * 70); print(name, f"({n_folds} folds pooled)" + ("  [train-only patients excluded]" if exclude_pats else ""))
        print(t.round(3).to_string())
        print(f"\nmacro-F1 (classes with >= {RELIABLE_MIN_PATIENTS} patients): {summ['macroF1_reliable']:.3f}")
        print(f"macro-F1 (all present classes):               {summ['macroF1_all_present']:.3f}")
        print(f"per-fold macro-F1: {np.round(fold_f1, 3)}  mean {summ['fold_macroF1_mean']:.3f} +/- {summ['fold_macroF1_std']:.3f}")
    return summ

def make_configs(epochs, patience):
    """Model zoo compared on identical folds. "arch" = timm model name, otherwise Mix-ViT."""
    base = {**STAGE2_CFG_CV, "epochs": epochs, "patience": patience}
    return {
        "mixvit_ce_only":    {**base, "mask_cls_weight": 0.0, "mask_bce_weight": 0.0, "shape_loss_weight": 0.0},
        "mixvit_full":       {**base},
        "mixvit_full_nocls": {**base, "no_cls_swap": True},

        # --- other models (plain cross-entropy, same folds). "arch" = timm model name ---
        "resnet18d":   {**base, "arch": "resnet18d",                    "lr_pretrained": 1e-4},
        "swin_tiny":   {**base, "arch": "swin_tiny_patch4_window7_224"},
        "deit_small":  {**base, "arch": "deit_small_patch16_224"},
        "vit_r50_b16": {**base, "arch": "vit_base_r50_s16_224.orig_in21k"},   # same R50+ViT-B pretraining family as Mix-ViT
    }

# Presets that reproduce the notebooks:
#   experiment : 3 epochs / patience 3, v1 folds   (model selection; one notebook per model group)
#   v1         : 20 epochs / patience 15, v1 folds (final myoclonic-forced CV training, mixvit_full_nocls)
#   v2         : 20 epochs / patience 15, v2 folds (final spsz+mysz+tnsz-forced CV training, results saved as <name>_v2)
PRESETS = {
    "experiment": dict(epochs=3, patience=3, folds="v1", suffix=""),
    "v1": dict(epochs=20, patience=15, folds="v1", suffix=""),
    "v2": dict(epochs=20, patience=15, folds="v2", suffix="_v2"),
}

def run_cv_preset(preset, models, fold_ids=None):
    """Build the folds of `preset` and run `run_cv` for every model name in `models`."""
    p = PRESETS[preset]
    cv_df, forced_df, _ = build_folds_v1() if p["folds"] == "v1" else build_folds_v2()
    configs = make_configs(p["epochs"], p["patience"])
    for name in models:
        run_cv(f"{name}{p['suffix']}", configs[name], cv_df, forced_df, folds=fold_ids)

def score_models(preset, models=None):
    """Pooled out-of-fold scoring and model comparison (same folds)."""
    p = PRESETS[preset]
    names = list(make_configs(p["epochs"], p["patience"])) if models is None else list(models)
    summaries = [s for s in (report_oof(f"{n}{p['suffix']}") for n in names) if s]
    if summaries:
        print("\n" + "=" * 70 + "\nModel comparison (same folds)")
        print(pd.DataFrame(summaries).set_index("model").round(3).to_string())
    return summaries

def rescore_v1_on_v2():
    """Part 7b: re-score the earlier v1 results on exactly the v2 validation patients."""
    _, _, train_only_pats = build_folds_v2()
    old_models = ["mixvit_full_nocls", "mixvit_full", "mixvit_ce_only", "vit_r50_b16", "deit_small", "swin_tiny"]
    old = [s for s in (report_oof(n, verbose=False, exclude_pats=train_only_pats) for n in old_models) if s]
    if old:
        print("v1 models re-scored on the v2 validation patients:")
        print(pd.DataFrame(old).set_index("model").round(3).to_string())
    else:
        print("No v1 files found in RESULTS_DIR. Run the v1 CV first.")
