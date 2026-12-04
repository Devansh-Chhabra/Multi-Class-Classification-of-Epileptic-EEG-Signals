"""Training engine: datasets, GPU augmentations (SpecAugment + hemisphere swap), EMA, optimiser / scheduler factories and the resumable `run_training` loop."""
import os
import copy
import hashlib
import json
import numpy as np
import pandas as pd
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from config import CHECKPOINT_DIR, DEVICE, RESULTS_DIR


LOADER_KW = dict(num_workers=2, pin_memory=torch.cuda.is_available(), persistent_workers=False)
USE_AMP = DEVICE.type == "cuda"
AMP_DTYPE = torch.float16 if USE_AMP else torch.bfloat16

class NpyTensorDataset(Dataset):
    """Reads .npy tensors directly from the processed dataset folders (<class>/<file>.npy)."""
    def __init__(self, root_dir, classes=None):
        self.samples = []
        if not os.path.isdir(root_dir):
            self.classes, self.targets = (list(classes) if classes else []), np.zeros(0, dtype=np.int64)
            return
        if classes is None:
            classes = sorted(d for d in os.listdir(root_dir)
                             if os.path.isdir(os.path.join(root_dir, d)) and any(f.endswith('.npy') for f in os.listdir(os.path.join(root_dir, d))))
        self.classes = list(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        for cls in self.classes:
            cls_dir = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_dir): continue
            for fname in sorted(os.listdir(cls_dir)):
                if fname.endswith('.npy'):
                    self.samples.append((os.path.join(cls_dir, fname), self.class_to_idx[cls]))
        self.targets = np.array([label for _, label in self.samples], dtype=np.int64)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        return torch.from_numpy(np.load(path)).float(), int(label)

    def patients(self):
        return np.array([os.path.basename(p).split('_')[0] for p, _ in self.samples])

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def to_device_float(xb):
    x = xb.to(DEVICE, non_blocking=True).float()
    return x.div_(255.0) if x.max() > 1.5 else x

# ---------------------------------------------------------------------------
# GPU Augmentations (SpecAugment + Left/Right Hemisphere Swap)
# ---------------------------------------------------------------------------
def _region_bounds(H, n=5):
    return [int(round(H * i / n)) for i in range(n + 1)]

def _resize_rows(t, h):
    return t if t.shape[-2] == h else F.interpolate(t, size=(h, t.shape[-1]), mode='bilinear', align_corners=False)

def hemisphere_swap(x):
    b = _region_bounds(x.shape[-2])
    s = [x[..., b[i]:b[i + 1], :] for i in range(5)]
    order = [1, 0, 3, 2, 4]
    return torch.cat([_resize_rows(s[order[i]], b[i + 1] - b[i]) for i in range(5)], dim=-2)

def spec_augment(x, p=0.5, max_w=20):
    B, C, H, W = x.shape
    dev = x.device
    apply = torch.rand(B, device=dev) < p
    tw = torch.randint(0, max_w + 1, (B,), device=dev)
    fw = torch.randint(0, max_w + 1, (B,), device=dev)
    t0 = (torch.rand(B, device=dev) * (W - tw + 1).float()).long()
    f0 = (torch.rand(B, device=dev) * (H - fw + 1).float()).long()
    cols = torch.arange(W, device=dev)[None]
    rows = torch.arange(H, device=dev)[None]
    tmask = (cols >= t0[:, None]) & (cols < (t0 + tw)[:, None]) & apply[:, None]
    fmask = (rows >= f0[:, None]) & (rows < (f0 + fw)[:, None]) & apply[:, None]
    mask = tmask[:, None, None, :] | fmask[:, None, :, None]
    return x.masked_fill(mask, 0.0)

def augment(x, cfg):
    if cfg.get("hemi_swap_p", 0) > 0:
        sel = torch.rand(x.shape[0], device=x.device) < cfg["hemi_swap_p"]
        if sel.any():
            x = x.clone(); x[sel] = hemisphere_swap(x[sel])
    if cfg.get("spec_augment_p", 0) > 0:
        x = spec_augment(x, cfg["spec_augment_p"], cfg.get("spec_mask_max", 20))
    return x


# ---------------------------------------------------------------------------
# Exponential Moving Average (EMA) of Model Weights
# ---------------------------------------------------------------------------
class EMA:
    def __init__(self, model, decay):
        self.decay, self.n = decay, 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters(): p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for p_ema, p_mod in zip(self.module.parameters(), model.parameters()):
            if p_ema.dtype.is_floating_point: p_ema.data.mul_(d).add_(p_mod.data.detach(), alpha=1 - d)
            else: p_ema.data.copy_(p_mod.data.detach())
        for b_ema, b_mod in zip(self.module.buffers(), model.buffers()):
            b_ema.copy_(b_mod.detach())

def make_optimizer(groups, weight_decay):
    param_groups = []
    for named, lr in groups:
        decay = [p for n, p in named if p.requires_grad and p.ndim > 1 and not n.endswith(("position_embeddings", "cls_token"))]
        no_decay = [p for n, p in named if p.requires_grad and not (p.ndim > 1 and not n.endswith(("position_embeddings", "cls_token")))]
        if decay: param_groups.append(dict(params=decay, lr=lr, weight_decay=weight_decay))
        if no_decay: param_groups.append(dict(params=no_decay, lr=lr, weight_decay=0.0))
    return torch.optim.AdamW(param_groups)

def make_scheduler(optimizer, total_steps, warmup_steps, min_ratio=0.01):
    def f(step):
        if warmup_steps > 0 and step < warmup_steps: return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + np.cos(np.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)

def cfg_hash(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]

def _atomic_save(obj, path):
    torch.save(obj, path + ".tmp"); os.replace(path + ".tmp", path)

def run_training(tag, model, train_ds, dev_ds, cfg, loss_step, evaluate, select_key, param_groups, resume=True, variant="v2", stop_after_epochs=None):
    """Generic training loop with EMA, AMP, resumable checkpoints and early stopping on the dev metric.

    variant "v2": Mix-ViT full training (re-seeds every epoch; resumes any unfinished checkpoint).
    variant "v1": Stage-1 CNN and the CV runs (no per-epoch re-seed; resumes only a checkpoint of the same config).
    stop_after_epochs: stop cleanly after this many epochs while keeping the LR schedule of cfg["epochs"]
    (the final Mix-ViT used the 100-epoch schedule and was stopped at epoch 88; best-dev weights are kept).
    """
    set_seed(cfg["seed"])
    model.to(DEVICE)
    g = torch.Generator(); g.manual_seed(cfg["seed"])
    if cfg.get("balanced_sampler", False):
        counts = np.bincount(train_ds.targets)
        sample_w = 1.0 / np.maximum(counts[train_ds.targets], 1)
        sampler = torch.utils.data.WeightedRandomSampler(
            weights=torch.from_numpy(sample_w).double(),
            num_samples=cfg.get("samples_per_epoch", 24000),
            replacement=True,
            generator=g,
        )
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler, drop_last=True, **LOADER_KW)
    else:
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=len(train_ds) > cfg["batch_size"],
                                  generator=g, **LOADER_KW)

    dev_loader = DataLoader(dev_ds, batch_size=cfg["batch_size"] * 2, shuffle=False, **LOADER_KW) if dev_ds is not None and len(dev_ds) else None
    if dev_loader is None:
        print("WARNING: no dev data - the last epoch is kept and no early stopping is possible.")

    optimizer = make_optimizer(param_groups, cfg["weight_decay"])
    steps_per_epoch = len(train_loader)
    scheduler = make_scheduler(optimizer, steps_per_epoch * cfg["epochs"], steps_per_epoch * cfg["warmup_epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    ema = EMA(model, cfg["ema_decay"]) if cfg.get("ema_decay") else None

    last_path = os.path.join(CHECKPOINT_DIR, f"{tag}_last.pth")
    best_path = os.path.join(CHECKPOINT_DIR, f"{tag}_best_weights.pth")
    h = cfg_hash(cfg)
    start_epoch, best_score, bad_epochs, history, best_metrics = 0, -float("inf"), 0, [], {}

    if resume and os.path.exists(last_path):
        st = torch.load(last_path, map_location=DEVICE, weights_only=False)
        can_resume = (st["epoch"] + 1 < cfg["epochs"]) if variant == "v2" else (st.get("cfg_hash") == h and not st.get("finished"))
        if can_resume:
            model.load_state_dict(st["model"]); optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"]); scaler.load_state_dict(st["scaler"])
            if ema and st.get("ema") is not None: ema.module.load_state_dict(st["ema"]); ema.n = st.get("ema_n", 0)
            start_epoch, best_score, bad_epochs = st["epoch"] + 1, st["best_score"], st["bad_epochs"]
            history, best_metrics = st["history"], st.get("best_metrics", {})
            print(f"[{tag}] resuming from epoch {start_epoch + 1} (best {select_key} so far = {best_score:.4f})")
        elif st.get("cfg_hash") == h and st.get("finished") and os.path.exists(best_path):
            print(f"[{tag}] already finished with this config - loading best weights (delete {last_path} to retrain).")
            target = ema.module if ema else model
            target.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=False))
            return target, st["history"], st.get("best_metrics", {})

    print(f"[{tag}] {len(train_ds)} train / {len(dev_ds) if dev_ds is not None else 0} dev samples, "
          f"{steps_per_epoch} steps/epoch, AMP={USE_AMP}")
    for epoch in range(start_epoch, cfg["epochs"]):
        if variant == "v2":
            set_seed(cfg["seed"] + epoch)
            g.manual_seed(cfg["seed"] + epoch)
        model.train()
        t0, tot, n, parts_sum = time.time(), 0.0, 0, {}
        for xb, yb in train_loader:
            xb = augment(to_device_float(xb), cfg)
            yb = yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                loss, parts = loss_step(model, xb, yb)
            scaler.scale(loss).backward()
            if cfg.get("grad_clip"):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(optimizer); scaler.update(); scheduler.step()
            if ema: ema.update(model)
            tot += loss.detach(); n += 1
            for k, v in parts.items(): parts_sum[k] = parts_sum.get(k, 0.0) + v
        train_loss = float(tot) / max(n, 1)
        parts_avg = {k: float(v) / max(n, 1) for k, v in parts_sum.items()}

        eval_model = ema.module if ema else model
        metrics = evaluate(eval_model, dev_loader) if dev_loader else {}
        score = metrics.get(select_key, float(epoch))
        if not np.isfinite(score): score = -1e9 + epoch
        improved = score > best_score
        row = dict(epoch=epoch + 1, train_loss=train_loss, lr=optimizer.param_groups[0]["lr"],
                   sec=time.time() - t0, **{f"train_{k}": v for k, v in parts_avg.items()},
                   **{f"dev_{k}": v for k, v in metrics.items() if isinstance(v, (int, float))})
        history.append(row)
        msg = " | ".join(f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, float) and k in
                         ("auroc", "auprc", "f1", "sensitivity", "specificity", "f1_score", "accuracy", "auc"))
        print(f"[{tag}] epoch {epoch + 1}/{cfg['epochs']} loss={train_loss:.4f} ({row['sec']:.0f}s) | {msg}"
              + ("  <-- best" if improved else ""))
        if improved:
            best_score, bad_epochs, best_metrics = score, 0, metrics
            _atomic_save(eval_model.state_dict(), best_path)
        else:
            bad_epochs += 1
        stop = dev_loader is not None and bad_epochs >= cfg["patience"]
        finished = stop or epoch + 1 == cfg["epochs"]
        _atomic_save(dict(cfg_hash=h, epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                          scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                          ema=ema.module.state_dict() if ema else None, ema_n=ema.n if ema else 0,
                          best_score=best_score, bad_epochs=bad_epochs, history=history,
                          best_metrics=best_metrics, finished=finished), last_path)
        if stop:
            print(f"[{tag}] early stopping: no dev improvement for {cfg['patience']} epochs.")
            break
        if stop_after_epochs and epoch + 1 >= stop_after_epochs:
            print(f"[{tag}] stopping after {epoch + 1} epochs as requested (LR schedule of {cfg['epochs']} epochs kept).")
            break

    target = ema.module if ema else model
    target.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=False))
    pd.DataFrame(history).to_csv(os.path.join(RESULTS_DIR, f"{tag}_history.csv"), index=False)
    return target, history, best_metrics
