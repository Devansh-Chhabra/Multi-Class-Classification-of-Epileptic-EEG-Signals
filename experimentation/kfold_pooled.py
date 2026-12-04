"""Extra experiment - 10-fold cross-validation on the pooled train + dev + eval Stage 2 windows (patient-dependent).

    python -m experimentation.kfold_pooled

Uses the "normalized" Mix-ViT and the 100-epoch recipe (40 epochs per fold, no early stopping).  Resumable per fold / epoch from
the local checkpoints in results/<experiment>/.  Pools the eval split by design: never use these models for the held-out cascade evaluation."""
import os
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
    top_k_accuracy_score)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from config import (DEVICE,
    RESULTS_DIR,
    SEIZURE_CLASSES,
    STAGE2_CFG_FULL_100,
    STAGE2_DIRS_KFOLD as STAGE2_DIRS,
    download_vit_weights)
from models.architectures import build_mixvit, set_mixvit_variant
from training.engine import (AMP_DTYPE,
    EMA,
    USE_AMP,
    augment,
    cfg_hash,
    make_optimizer,
    make_scheduler,
    set_seed,
    to_device_float)
from training.train_mixvit import predict_stage2, stage2_class_weights


# ============================ K-fold experiment settings ======================
N_FOLDS    = 10
KFOLD_SEED = 42
MODEL_ARCH = "mixvit_r50_b16"   # "mixvit_r50_b16": our Stage 2 Mix-ViT (ResNetV2-50 + part grouping + ViT blocks)
                                # "vit_r50_b16":    plain hybrid R50+ViT-B/16 from timm (vit_base_r50_s16_224.orig_in21k)
KFOLD_CFG = dict(STAGE2_CFG_FULL_100, epochs=40, patience=None)  # fixed 40 epochs per fold, cosine LR to the end, no early stopping
EVAL_EVERY    = 5      # log val-fold metrics every N epochs for the learning curve (0 = only at the end); never used to pick weights
TIME_BUDGET_H = None   # None = no session time limit (set e.g. 11.0 to stop cleanly before a 12 h job limit; the next run resumes)
MIN_WINDOWS_PER_CLASS = N_FOLDS   # a class needs at least one window per fold to be stratified; rarer classes are dropped
REPORT_TTA  = True     # also report metrics with hemisphere-swap test-time augmentation
N_BOOTSTRAP = 1000     # bootstrap resamples for the 95% CIs of the pooled out-of-fold metrics
LOADER_WORKERS = min(4, os.cpu_count() or 2)

EXPERIMENT = f"kfold{N_FOLDS}_mixed_{MODEL_ARCH}"
KFOLD_DIR  = os.path.join(RESULTS_DIR, EXPERIMENT)
os.makedirs(KFOLD_DIR, exist_ok=True)

WINDOWS, KFOLD_CLASSES, NUM_CLASSES = None, None, None     # filled by prepare_windows()

# ---------------------------- Pool train + dev + eval and make the folds ----------------------------
# Every Stage 2 window from the three datasets goes into one pool. Folds are stratified by seizure type at the
# WINDOW level, so windows from the same patient (and the same recording / seizure) can sit in both the training
# and the validation part of a fold. This is the patient-dependent (sample-wise) protocol asked for; the split is
# saved to splits.json so every resumed session and every teammate uses exactly the same folds.

class PooledNpyDataset(Dataset):
    def __init__(self, paths, labels):
        self.paths = list(paths)
        self.targets = np.asarray(labels, dtype=np.int64)
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        return torch.from_numpy(np.load(self.paths[i])).float(), int(self.targets[i])

def list_windows():
    rows = []
    for source, d in STAGE2_DIRS.items():
        for cls in sorted(os.listdir(d)):
            cdir = os.path.join(d, cls)
            if not os.path.isdir(cdir): continue
            for f in sorted(os.listdir(cdir)):
                if f.endswith(".npy"):
                    rows.append((f"{source}/{cls}/{f}", os.path.join(cdir, f), source, cls,
                                 f.split("_s2_")[0], f.split("_")[0]))
    return pd.DataFrame(rows, columns=["key", "path", "source", "cls", "recording", "patient"])

def prepare_windows():
    """Pool every Stage 2 window of train + dev + eval and build (or load) the stratified K-fold split."""
    global WINDOWS, KFOLD_CLASSES, NUM_CLASSES
    WINDOWS = list_windows()
    if WINDOWS.empty:
        raise RuntimeError("No .npy windows found in the stage2/ folders.")
    print(f"Pooled {len(WINDOWS)} Stage 2 windows from {WINDOWS.patient.nunique()} patients "
          f"({WINDOWS.recording.nunique()} recordings)")
    print(pd.crosstab(WINDOWS.cls, WINDOWS.source, margins=True, margins_name="total").to_string(), "\n")

    _counts = WINDOWS.cls.value_counts()
    _order = [c for c in SEIZURE_CLASSES if c in _counts.index] + sorted(set(_counts.index) - set(SEIZURE_CLASSES))
    KFOLD_CLASSES = [c for c in _order if _counts[c] >= MIN_WINDOWS_PER_CLASS]
    _dropped = [c for c in _order if c not in KFOLD_CLASSES]
    if _dropped:
        print(f"WARNING: dropping {_dropped}: fewer than {MIN_WINDOWS_PER_CLASS} windows, so they cannot appear in every fold.")
    for c in KFOLD_CLASSES:
        if _counts[c] < 10 * N_FOLDS:
            print(f"NOTE: '{c}' has only {_counts[c]} windows (~{_counts[c] // N_FOLDS} per validation fold); "
                  f"its per-class metrics will be noisy.")
    WINDOWS = WINDOWS[WINDOWS.cls.isin(KFOLD_CLASSES)].reset_index(drop=True)
    WINDOWS["label"] = WINDOWS.cls.map({c: i for i, c in enumerate(KFOLD_CLASSES)}).astype(int)
    NUM_CLASSES = len(KFOLD_CLASSES)

    SPLITS_PATH = os.path.join(KFOLD_DIR, "splits.json")
    if os.path.exists(SPLITS_PATH):
        with open(SPLITS_PATH) as f:
            _sp = json.load(f)
        missing = set(WINDOWS.key) - set(_sp["fold_of"])
        if _sp["n_folds"] != N_FOLDS or _sp["classes"] != KFOLD_CLASSES or missing:
            raise RuntimeError(f"{SPLITS_PATH} was made for a different data set or N_FOLDS ({len(missing)} windows not in it). "
                               f"Change EXPERIMENT or delete the old splits to start a new experiment.")
        WINDOWS["fold"] = WINDOWS.key.map(_sp["fold_of"]).astype(int)
        print(f"Loaded the existing {N_FOLDS}-fold split from splits.json")
    else:
        WINDOWS["fold"] = -1
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=KFOLD_SEED)
        for k, (_, val_idx) in enumerate(skf.split(np.zeros(len(WINDOWS)), WINDOWS.label.values)):
            WINDOWS.loc[val_idx, "fold"] = k
        with open(SPLITS_PATH, "w") as f:
            json.dump(dict(n_folds=N_FOLDS, seed=KFOLD_SEED, classes=KFOLD_CLASSES,
                           fold_of=dict(zip(WINDOWS.key, WINDOWS.fold.astype(int).tolist()))), f)
        print(f"Created a new stratified {N_FOLDS}-fold split (seed {KFOLD_SEED}) -> splits.json")

    print("\nValidation windows per fold:")
    print(pd.crosstab(WINDOWS.cls, WINDOWS.fold.map(lambda k: f"fold {k + 1}")).reindex(KFOLD_CLASSES).to_string())

    # How much the folds share patients / recordings (report this in the paper next to the patient-independent result)
    _overlap = []
    for k in range(N_FOLDS):
        tr, va = WINDOWS[WINDOWS.fold != k], WINDOWS[WINDOWS.fold == k]
        _overlap.append(dict(fold=k + 1, val_windows=len(va),
                             val_windows_patient_seen_in_train=f"{100 * va.patient.isin(set(tr.patient)).mean():.1f}%",
                             val_windows_recording_seen_in_train=f"{100 * va.recording.isin(set(tr.recording)).mean():.1f}%"))
    print("\nPatient / recording overlap between training and validation parts:")
    print(pd.DataFrame(_overlap).to_string(index=False))
    WINDOWS.drop(columns=["path"]).to_csv(os.path.join(KFOLD_DIR, "windows_and_folds.csv"), index=False)

# ---------------------------- Model ----------------------------
class HybridViTR50B16(nn.Module):
    """Plain hybrid R50+ViT-B/16 (timm), with the same interface as MixViT so the training loop works for both."""
    def __init__(self, num_classes, dropout_rate=0.2, pretrained=True):
        super().__init__()
        self.net = timm.create_model("vit_base_r50_s16_224.orig_in21k", pretrained=pretrained,
                                     num_classes=num_classes, drop_rate=dropout_rate)
        self.class_weights, self.label_smoothing = None, 0.0
    def set_class_weights(self, w):
        self.class_weights = w
    def forward(self, x, labels=None):
        logits = self.net(x * 2.0 - 1.0)  # orig_in21k weights expect mean 0.5 / std 0.5
        if labels is None:
            return logits, None
        ce = F.cross_entropy(logits.float(), labels, weight=self.class_weights, label_smoothing=self.label_smoothing)
        return ce, None, None, logits, None
    def compute_loss(self, ce, mask_ce, bce, assign, **_):
        return ce, {"ce": ce.detach()}
    def param_groups(self):
        pre, new = [], []
        for n, p in self.named_parameters():
            (new if n.startswith("net.head") else pre).append((n, p))
        return pre, new

def build_kfold_model(num_classes, cfg):
    if MODEL_ARCH == "mixvit_r50_b16":
        return build_mixvit(num_classes, cfg, pretrained=True)   # fresh ImageNet-21k R50+ViT-B/16 weights every fold
    if MODEL_ARCH == "vit_r50_b16":
        return HybridViTR50B16(num_classes, cfg["dropout"], pretrained=True)
    raise ValueError(f"Unknown MODEL_ARCH {MODEL_ARCH}")

# ---------------------------- Metrics ----------------------------
SUMMARY_KEYS = ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "precision_macro", "precision_weighted",
                "sensitivity_macro", "specificity_macro", "specificity_weighted", "auroc_macro", "auroc_weighted",
                "auprc_macro", "cohen_kappa", "mcc", "top2_accuracy", "log_loss"]

def full_metrics(y, prob, classes):
    """All window-level multiclass metrics. Returns (summary dict, per-class DataFrame, confusion matrix)."""
    y = np.asarray(y, int); prob = np.asarray(prob, float)
    K = len(classes); labels = np.arange(K); pred = prob.argmax(1)
    cm = confusion_matrix(y, pred, labels=labels)
    prec, sens, f1, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp; tn = cm.sum() - tp - fp - fn
    spec = np.where(tn + fp > 0, tn / np.maximum(tn + fp, 1), np.nan)
    Y = np.eye(K)[y]
    auroc = np.array([roc_auc_score(Y[:, i], prob[:, i]) if 0 < Y[:, i].sum() < len(y) else np.nan for i in labels])
    auprc = np.array([average_precision_score(Y[:, i], prob[:, i]) if Y[:, i].sum() > 0 else np.nan for i in labels])
    w = sup / max(sup.sum(), 1)
    p_clip = np.clip(prob, 1e-7, 1.0); p_clip /= p_clip.sum(1, keepdims=True)
    summary = dict(
        n_windows=int(len(y)),
        accuracy=accuracy_score(y, pred),
        balanced_accuracy=balanced_accuracy_score(y, pred),
        f1_macro=float(f1.mean()), f1_weighted=float((f1 * w).sum()),
        precision_macro=float(prec.mean()), precision_weighted=float((prec * w).sum()),
        sensitivity_macro=float(sens.mean()),
        specificity_macro=float(np.nanmean(spec)), specificity_weighted=float(np.nansum(spec * w)),
        auroc_macro=float(np.nanmean(auroc)), auroc_weighted=float(np.nansum(np.nan_to_num(auroc) * w)),
        auprc_macro=float(np.nanmean(auprc)),
        cohen_kappa=cohen_kappa_score(y, pred), mcc=matthews_corrcoef(y, pred),
        top2_accuracy=top_k_accuracy_score(y, prob, k=2, labels=labels) if K > 2 else float("nan"),
        log_loss=log_loss(y, p_clip, labels=labels),
    )
    summary = {k: float(v) if k != "n_windows" else v for k, v in summary.items()}
    per_class = pd.DataFrame(dict(cls=classes, support=sup, precision=prec, sensitivity=sens, specificity=spec,
                                  f1=f1, auroc=auroc, auprc=auprc))
    return summary, per_class, cm

def _cm_summary(cm):
    """Fast confusion-matrix metrics for the bootstrap."""
    cm = cm.astype(float); n = cm.sum(); tp = np.diag(cm)
    rows, cols = cm.sum(1), cm.sum(0)
    present = rows > 0
    sens = np.divide(tp, rows, out=np.zeros_like(tp), where=rows > 0)
    prec = np.divide(tp, cols, out=np.zeros_like(tp), where=cols > 0)
    f1 = np.divide(2 * prec * sens, prec + sens, out=np.zeros_like(tp), where=(prec + sens) > 0)
    fp = cols - tp; tn = n - rows - fp
    spec = np.divide(tn, tn + fp, out=np.zeros_like(tp), where=(tn + fp) > 0)
    pe = (rows * cols).sum() / n ** 2
    mcc_den = np.sqrt((n ** 2 - (cols ** 2).sum()) * (n ** 2 - (rows ** 2).sum()))
    return dict(accuracy=tp.sum() / n, balanced_accuracy=sens[present].mean(), f1_macro=f1.mean(),
                f1_weighted=(f1 * rows).sum() / n, precision_macro=prec.mean(), precision_weighted=(prec * rows).sum() / n,
                sensitivity_macro=sens.mean(), specificity_macro=spec.mean(),
                specificity_weighted=(spec * rows).sum() / n, cohen_kappa=(tp.sum() / n - pe) / (1 - pe) if pe < 1 else 0.0,
                mcc=(tp.sum() * n - (cols * rows).sum()) / mcc_den if mcc_den > 0 else 0.0)

def bootstrap_ci(y, prob, groups=None, n_boot=1000, n_boot_auc=200, seed=0):
    """95% percentile CIs. With `groups` (patient IDs) whole patients are resampled (cluster bootstrap): windows of one
    patient are strongly correlated, so resampling single windows would give CIs that are too narrow."""
    y = np.asarray(y, int); prob = np.asarray(prob); K = prob.shape[1]; pred = prob.argmax(1)
    rng = np.random.default_rng(seed); samples = {}
    if groups is None:
        groups = np.arange(len(y))
    _, gid = np.unique(np.asarray(groups), return_inverse=True)
    members = np.split(np.argsort(gid, kind="stable"), np.cumsum(np.bincount(gid))[:-1])
    n_groups = len(members)
    for b in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, n_groups, n_groups)])
        n = len(idx)
        cm = np.bincount(y[idx] * K + pred[idx], minlength=K * K).reshape(K, K)
        stats = _cm_summary(cm)
        if b < n_boot_auc:
            Y = np.eye(K)[y[idx]]
            stats["auroc_macro"] = np.nanmean([roc_auc_score(Y[:, i], prob[idx, i]) if 0 < Y[:, i].sum() < n else np.nan
                                               for i in range(K)])
        for k, v in stats.items():
            samples.setdefault(k, []).append(v)
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in samples.items()}

def print_metrics(title, summary, per_class):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    for k in SUMMARY_KEYS:
        v = summary[k]
        print(f"  {k:22s} {v:.4f}" if k == "log_loss" else f"  {k:22s} {100 * v:6.2f}%")
    pc = per_class.copy()
    for c in ["precision", "sensitivity", "specificity", "f1", "auroc", "auprc"]:
        pc[c] = (100 * pc[c]).round(2)
    print(pc.to_string(index=False))

KFOLD_LOADER_KW = dict(num_workers=LOADER_WORKERS, pin_memory=torch.cuda.is_available(), persistent_workers=False)
SAFETY_MARGIN_S = 15 * 60   # time kept free at the end of a session for saving
SESSION_T0 = time.time()

def _time_left():
    if TIME_BUDGET_H is None: return float("inf")      # no session time limit when running locally
    return TIME_BUDGET_H * 3600 - (time.time() - SESSION_T0)

def _fold_paths(k):
    p = lambda name: os.path.join(KFOLD_DIR, f"fold{k}_{name}")
    return dict(last=p("last.pth"), final=p("final_ema_weights.pth"), metrics=p("metrics.json"),
                preds=p("predictions.npz"), history=p("history.csv"))

def evaluate_fold(model, val_ds, tta=False):
    dl = DataLoader(val_ds, batch_size=KFOLD_CFG["batch_size"] * 2, shuffle=False, **KFOLD_LOADER_KW)
    prob, y = predict_stage2(model, dl, tta_hemi_swap=tta)
    return prob, y

def train_fold(k):
    """Train fold k for KFOLD_CFG['epochs'] epochs and evaluate the final EMA weights on its validation part.
    Returns True when the fold is finished, False when the session's time budget ran out (resume in the next run)."""
    cfg, P = KFOLD_CFG, _fold_paths(k)
    if os.path.exists(P["metrics"]):
        print(f"[fold {k + 1}] already finished."); return True
    tr = WINDOWS[WINDOWS.fold != k]; va = WINDOWS[WINDOWS.fold == k]
    train_ds = PooledNpyDataset(tr.path, tr.label); val_ds = PooledNpyDataset(va.path, va.label)

    seed = cfg["seed"] + 1000 * k
    set_seed(seed)
    model = build_kfold_model(NUM_CLASSES, cfg).to(DEVICE)
    model.set_class_weights(stage2_class_weights(train_ds.targets, NUM_CLASSES, cfg["class_weighting"],
                                                 cfg["max_weight_ratio"]).to(DEVICE))
    model.label_smoothing = cfg["label_smoothing"]

    g = torch.Generator(); g.manual_seed(seed)
    counts = np.bincount(train_ds.targets, minlength=NUM_CLASSES)
    sampler = WeightedRandomSampler(torch.from_numpy(1.0 / np.maximum(counts[train_ds.targets], 1)).double(),
                                    num_samples=cfg["samples_per_epoch"], replacement=True, generator=g)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler, drop_last=True, **KFOLD_LOADER_KW)

    pre, new = model.param_groups()
    groups = [(pre, cfg["lr_pretrained"]), (new, cfg["lr_new"])] if pre else [(new, cfg["lr_new"])]
    optimizer = make_optimizer(groups, cfg["weight_decay"])
    steps = len(train_loader)
    scheduler = make_scheduler(optimizer, steps * cfg["epochs"], steps * cfg["warmup_epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    ema = EMA(model, cfg["ema_decay"])

    h, start, history = cfg_hash(dict(cfg, arch=MODEL_ARCH, fold=k, n_folds=N_FOLDS)), 0, []
    if os.path.exists(P["last"]):
        st = torch.load(P["last"], map_location=DEVICE, weights_only=False)
        if st.get("cfg_hash") != h:
            raise RuntimeError(f"{P['last']} was trained with a different config. Restore it or change EXPERIMENT.")
        model.load_state_dict(st["model"]); optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"]); scaler.load_state_dict(st["scaler"])
        ema.module.load_state_dict(st["ema"]); ema.n = st["ema_n"]
        start, history = st["epoch"] + 1, st["history"]
        print(f"[fold {k + 1}] resuming at epoch {start + 1}/{cfg['epochs']}")
    print(f"[fold {k + 1}/{N_FOLDS}] train {len(train_ds)} windows, val {len(val_ds)} windows, "
          f"{steps} steps/epoch, AMP={USE_AMP}")

    def save_last(epoch):
        torch.save(dict(cfg_hash=h, epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), ema=ema.module.state_dict(),
                        ema_n=ema.n, history=history), P["last"] + ".tmp")
        os.replace(P["last"] + ".tmp", P["last"])
        pd.DataFrame(history).to_csv(P["history"], index=False)

    epoch_times = [r["sec"] for r in history]
    eval_time = max([r.get("eval_sec", 0) for r in history] + [0])
    for epoch in range(start, cfg["epochs"]):
        est_epoch = np.median(epoch_times[-3:]) if epoch_times else 0
        est_final = (2 if REPORT_TTA else 1) * (eval_time or est_epoch * 0.5) if epoch + 1 == cfg["epochs"] else 0
        if epoch_times and _time_left() < 1.1 * est_epoch + est_final + SAFETY_MARGIN_S:
            print(f"[fold {k + 1}] time budget reached before epoch {epoch + 1}: saving and stopping. "
                  f"Run the notebook again to continue.")
            return False
        set_seed(seed + epoch); g.manual_seed(seed + epoch)
        model.train()
        t0, tot, n, parts_sum = time.time(), 0.0, 0, {}
        for xb, yb in train_loader:
            xb = augment(to_device_float(xb), cfg)
            yb = yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                ce, mask_ce, bce, logits, assign = model(xb, labels=yb)
                loss, parts = model.compute_loss(ce, mask_ce, bce, assign, shape_loss_weight=cfg["shape_loss_weight"],
                                                 mask_cls_weight=cfg["mask_cls_weight"], mask_weight=cfg["mask_bce_weight"])
            scaler.scale(loss).backward()
            if cfg.get("grad_clip"):
                scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(optimizer); scaler.update(); scheduler.step(); ema.update(model)
            tot += loss.detach(); n += 1
            for kk, v in parts.items(): parts_sum[kk] = parts_sum.get(kk, 0.0) + v
        row = dict(epoch=epoch + 1, train_loss=float(tot) / max(n, 1), lr=optimizer.param_groups[0]["lr"],
                   sec=time.time() - t0, **{f"train_{kk}": float(v) / max(n, 1) for kk, v in parts_sum.items()})
        epoch_times.append(row["sec"])
        msg = ""
        if EVAL_EVERY and (epoch + 1) % EVAL_EVERY == 0 and epoch + 1 < cfg["epochs"]:
            t1 = time.time()
            p, y = evaluate_fold(ema.module, val_ds)
            s, _, _ = full_metrics(y, p, KFOLD_CLASSES)
            row.update(eval_sec=time.time() - t1, val_accuracy=s["accuracy"], val_f1_macro=s["f1_macro"],
                       val_auroc_macro=s["auroc_macro"])
            eval_time = row["eval_sec"]
            msg = f" | val acc={s['accuracy']:.4f} macro-F1={s['f1_macro']:.4f} AUROC={s['auroc_macro']:.4f}"
        history.append(row)
        print(f"[fold {k + 1}] epoch {epoch + 1}/{cfg['epochs']} loss={row['train_loss']:.4f} ({row['sec']:.0f}s){msg}")
        save_last(epoch)

    # ---- final evaluation of the last-epoch EMA weights on this fold's validation windows ----
    final_model = ema.module.eval()
    prob, y = evaluate_fold(final_model, val_ds)
    out = dict(fold=k + 1, epochs=cfg["epochs"], arch=MODEL_ARCH, classes=KFOLD_CLASSES,
               n_train=len(train_ds), n_val=len(val_ds))
    s, pc, cm = full_metrics(y, prob, KFOLD_CLASSES)
    out.update(metrics=s, per_class=pc.to_dict(orient="list"), confusion_matrix=cm.tolist())
    print_metrics(f"Fold {k + 1}/{N_FOLDS}: final EMA weights on the validation fold", s, pc)
    arrays = dict(window_index=va.index.values, y=y, prob=prob)
    if REPORT_TTA:
        prob_tta, _ = evaluate_fold(final_model, val_ds, tta=True)
        s_t, pc_t, cm_t = full_metrics(y, prob_tta, KFOLD_CLASSES)
        out.update(metrics_tta=s_t, per_class_tta=pc_t.to_dict(orient="list"), confusion_matrix_tta=cm_t.tolist())
        arrays["prob_tta"] = prob_tta
        print(f"  with hemisphere-swap TTA: acc={s_t['accuracy']:.4f} macro-F1={s_t['f1_macro']:.4f} "
              f"AUROC={s_t['auroc_macro']:.4f}")
    torch.save({"arch": MODEL_ARCH, "classes": KFOLD_CLASSES, "fold": k + 1, "model_cfg": cfg,
                "state_dict": {kk: v.detach().cpu() for kk, v in final_model.state_dict().items()}}, P["final"])
    np.savez_compressed(P["preds"], **arrays)
    pd.DataFrame(history).to_csv(P["history"], index=False)
    with open(P["metrics"], "w") as f:
        json.dump(out, f, indent=2, default=float)
    if os.path.exists(P["last"]):
        os.remove(P["last"])
    del model, ema, optimizer
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return True

def run_kfold():
    """Train every fold (resumable) and return True when all folds are finished."""
    set_mixvit_variant("normalized")
    download_vit_weights()
    if WINDOWS is None:
        prepare_windows()
    ALL_FOLDS_DONE = True
    for _k in range(N_FOLDS):
        if not os.path.exists(_fold_paths(_k)["metrics"]) and _time_left() < SAFETY_MARGIN_S + 1800:
            print(f"Not enough session time left to start fold {_k + 1}. Run the notebook again.")
            ALL_FOLDS_DONE = False; break
        if not train_fold(_k):
            ALL_FOLDS_DONE = False; break
    print("\nAll folds finished." if ALL_FOLDS_DONE else "\nStopped early; the next run continues from here.")
    return ALL_FOLDS_DONE

# ---------------------------- Cross-validation report ----------------------------
# Two views, both standard for K-fold papers:
#   (1) mean +- std of each metric over the K folds (each fold's model scored on its own validation windows)
#   (2) pooled out-of-fold (OOF): every window predicted once by the model that did not train on it,
#       all K folds concatenated, with 95% bootstrap CIs.
def cv_report(variant=""):
    sfx = f"_{variant}" if variant else ""
    folds = [json.load(open(_fold_paths(k)["metrics"])) for k in range(N_FOLDS)]
    per_fold = pd.DataFrame([dict(fold=f["fold"], **f[f"metrics{sfx}"]) for f in folds]).set_index("fold")
    stats = per_fold[SUMMARY_KEYS].agg(["mean", "std"])
    per_fold_out = pd.concat([per_fold, stats.rename(index={"mean": "mean", "std": "std"})])

    pc = pd.concat([pd.DataFrame(f[f"per_class{sfx}"]).assign(fold=f["fold"]) for f in folds])
    pc_cols = ["precision", "sensitivity", "specificity", "f1", "auroc", "auprc"]
    pc_stats = pc.groupby("cls", sort=False)[pc_cols].agg(["mean", "std"])

    oof_y, oof_p, oof_idx = [], [], []
    for k in range(N_FOLDS):
        z = np.load(_fold_paths(k)["preds"])
        oof_y.append(z["y"]); oof_p.append(z[f"prob{sfx}"]); oof_idx.append(z["window_index"])
    oof_y, oof_p, oof_idx = np.concatenate(oof_y), np.concatenate(oof_p), np.concatenate(oof_idx)
    s, pooled_pc, cm = full_metrics(oof_y, oof_p, KFOLD_CLASSES)
    ci = bootstrap_ci(oof_y, oof_p, groups=WINDOWS.loc[oof_idx, "patient"].values, n_boot=N_BOOTSTRAP)
    return per_fold_out, pc_stats, (oof_y, oof_p, oof_idx), s, pooled_pc, cm, ci

def _fmt(v, pct=True):
    return f"{100 * v:.2f}" if pct else f"{v:.4f}"

def paper_table(per_fold_out, s, ci):
    rows = []
    for k in SUMMARY_KEYS:
        pct = k != "log_loss"
        m, sd = per_fold_out.loc["mean", k], per_fold_out.loc["std", k]
        pooled = _fmt(s[k], pct) + (f" [{_fmt(ci[k][0], pct)}, {_fmt(ci[k][1], pct)}]" if k in ci else "")
        rows.append(dict(metric=k, **{"mean ± std over folds": f"{_fmt(m, pct)} ± {_fmt(sd, pct)}",
                                      "pooled OOF [95% CI]": pooled}))
    return pd.DataFrame(rows)

def plot_cm(cm, title, path):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    for ax, mat, ttl, fmt in ((axes[0], cm, "counts", "d"), (axes[1], cmn, "row-normalised (recall)", ".2f")):
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(NUM_CLASSES), KFOLD_CLASSES, rotation=45); ax.set_yticks(range(NUM_CLASSES), KFOLD_CLASSES)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{title}: {ttl}")
        thr = mat.max() / 2
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center", fontsize=8,
                        color="white" if mat[i, j] > thr else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.show(); plt.close(fig)

def write_report(ALL_FOLDS_DONE=True):
    """Pooled out-of-fold metrics, per-fold tables, confusion matrix and summary.md (needs all folds finished)."""
    if ALL_FOLDS_DONE:
        REPORT_DIR = os.path.join(KFOLD_DIR, "report"); os.makedirs(REPORT_DIR, exist_ok=True)
        report_files, md = [], [f"# {N_FOLDS}-fold CV, pooled train+dev+eval, patient-dependent split ({MODEL_ARCH})\n",
                                f"{len(WINDOWS)} windows, {WINDOWS.patient.nunique()} patients, classes: {', '.join(KFOLD_CLASSES)}; "
                                f"{KFOLD_CFG['epochs']} epochs per fold, final-epoch EMA weights, no early stopping.\n"]
        for variant in [""] + (["tta"] if REPORT_TTA else []):
            name = "with hemisphere-swap TTA" if variant else "no TTA"
            tag = f"_{variant}" if variant else ""
            per_fold_out, pc_stats, (oy, op, oi), s, pooled_pc, cm, ci = cv_report(variant)
            table = paper_table(per_fold_out, s, ci)

            print(f"\n{'#' * 80}\n#  {N_FOLDS}-FOLD CROSS-VALIDATION RESULTS ({name})\n{'#' * 80}")
            print("\nPer-fold metrics (%, log_loss raw):")
            show = per_fold_out[SUMMARY_KEYS].copy()
            show[[c for c in SUMMARY_KEYS if c != "log_loss"]] *= 100
            print(show.round(2).to_string())
            print("\nPaper table:"); print(table.to_string(index=False))
            print_metrics(f"Pooled out-of-fold metrics ({name}, {len(oy)} windows)", s, pooled_pc)
            print("\nPer-class mean ± std over folds (%):")
            pcs = pc_stats.copy() * 100
            print(pd.DataFrame({c: pcs[(c, "mean")].round(2).astype(str) + " ± " + pcs[(c, "std")].round(2).astype(str)
                                for c in ["precision", "sensitivity", "specificity", "f1", "auroc", "auprc"]}).to_string())

            files = {f"per_fold_metrics{tag}.csv": per_fold_out, f"paper_table{tag}.csv": table,
                     f"per_class_pooled_oof{tag}.csv": pooled_pc, f"per_class_mean_std{tag}.csv": pc_stats}
            for fn, df in files.items():
                df.to_csv(os.path.join(REPORT_DIR, fn), index=fn.startswith(("per_fold", "per_class_mean")))
            with open(os.path.join(REPORT_DIR, f"pooled_oof_metrics{tag}.json"), "w") as f:
                json.dump(dict(metrics=s, ci95=ci, confusion_matrix=cm.tolist(), classes=KFOLD_CLASSES), f, indent=2)
            oof = WINDOWS.loc[oi, ["key", "source", "patient", "recording", "cls", "fold"]].copy()
            oof["fold"] += 1; oof["pred"] = [KFOLD_CLASSES[i] for i in op.argmax(1)]
            for j, c in enumerate(KFOLD_CLASSES): oof[f"p_{c}"] = op[:, j]
            oof.to_csv(os.path.join(REPORT_DIR, f"oof_predictions{tag}.csv"), index=False)
            plot_cm(cm, f"Pooled OOF ({name})", os.path.join(REPORT_DIR, f"confusion_matrix{tag}.png"))
            report_files += [os.path.join(REPORT_DIR, fn) for fn in list(files) + [f"pooled_oof_metrics{tag}.json",
                             f"oof_predictions{tag}.csv", f"confusion_matrix{tag}.png"]]
            try:
                md += [f"\n## {name}\n", table.to_markdown(index=False)]
            except ImportError:
                md += [f"\n## {name}\n", table.to_string(index=False)]

        with open(os.path.join(REPORT_DIR, "summary.md"), "w") as f:
            f.write("\n".join(md) + "\n")
        report_files.append(os.path.join(REPORT_DIR, "summary.md"))
        print(f"\nReport files saved in {REPORT_DIR}.")
    else:
        print("Report skipped: not all folds are finished yet.")


if __name__ == "__main__":
    prepare_windows()
    write_report(run_kfold())
