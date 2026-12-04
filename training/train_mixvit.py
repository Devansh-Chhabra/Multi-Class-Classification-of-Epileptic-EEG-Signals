"""Step 3 - train the Stage 2 multi-class Mix-ViT (8 seizure types).

    python -m training.train_mixvit                # 100-epoch schedule, stopped after epoch 88 (best-dev weights kept)"""
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from config import DEVICE, STAGE2_CFG, STAGE2_CKPT, STAGE2_DEV_DIR, STAGE2_TRAIN_DIR, download_vit_weights
from evaluation.metrics import calculate_evaluation_metrics
from models.architectures import build_mixvit, set_mixvit_variant
from training.engine import (AMP_DTYPE,
    LOADER_KW,
    NpyTensorDataset,
    USE_AMP,
    hemisphere_swap,
    run_training,
    to_device_float)


def stage2_class_weights(targets, num_classes, mode="sqrt_inv", max_ratio=10.0, beta=0.999):
    counts = np.bincount(targets, minlength=num_classes).astype(float)
    if mode == "none":
        return torch.ones(num_classes, dtype=torch.float)
    if mode == "effective":
        eff = 1.0 - np.power(beta, counts)
        w = (1.0 - beta) / np.where(eff == 0, 1.0, eff)
    else:
        w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    present = counts > 0
    if present.any():
        w = np.minimum(w, w[present].min() * max_ratio)
        w = w / w[present].mean()
    return torch.tensor(w, dtype=torch.float)

@torch.no_grad()
def predict_stage2(model, loader, tta_hemi_swap=False):
    model.eval()
    probs, labels = [], []
    for xb, yb in loader:
        x = to_device_float(xb)
        with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
            p = torch.softmax(model(x)[0].float(), dim=1)
            if tta_hemi_swap:
                p = 0.5 * (p + torch.softmax(model(hemisphere_swap(x))[0].float(), dim=1))
        probs.append(p.cpu().numpy()); labels.append(yb.numpy())
    return np.concatenate(probs), np.concatenate(labels)

def make_eval_stage2(num_classes):
    def _eval(model, loader):
        p, y = predict_stage2(model, loader)
        return calculate_evaluation_metrics(y, p.argmax(1), p, num_classes, verbose=False)
    return _eval

def train_stage2(cfg=STAGE2_CFG, tag="stage2_vit", save_path=STAGE2_CKPT, stop_after_epochs=None):
    set_mixvit_variant("normalized")
    download_vit_weights()
    train_ds = NpyTensorDataset(STAGE2_TRAIN_DIR)
    if len(train_ds) == 0:
        raise RuntimeError(f"Stage 2 train folder is empty ({STAGE2_TRAIN_DIR}).")
    dev_ds = NpyTensorDataset(STAGE2_DEV_DIR, classes=train_ds.classes) if os.path.exists(STAGE2_DEV_DIR) else None
    num_classes = len(train_ds.classes)
    counts = np.bincount(train_ds.targets, minlength=num_classes)
    print(f"Stage 2: {len(train_ds)} train windows across {len(set(train_ds.patients()))} patients")
    print("  train counts: " + ", ".join(f"{c}={n}" for c, n in zip(train_ds.classes, counts)))
    if dev_ds is not None and len(dev_ds):
        print("  dev counts:   " + ", ".join(f"{c}={n}" for c, n in zip(train_ds.classes, np.bincount(dev_ds.targets, minlength=num_classes))))

    model = build_mixvit(num_classes, cfg)
    weights = stage2_class_weights(train_ds.targets, num_classes, cfg["class_weighting"], cfg["max_weight_ratio"])
    print("  class weights: " + ", ".join(f"{c}={w:.2f}" for c, w in zip(train_ds.classes, weights.tolist())))
    model.set_class_weights(weights.to(DEVICE))
    model.label_smoothing = cfg["label_smoothing"]

    def loss_step(m, x, y):
        ce, mask_ce, bce, logits, assign = m(x, labels=y)
        return m.compute_loss(ce, mask_ce, bce, assign, shape_loss_weight=cfg["shape_loss_weight"],
                              mask_cls_weight=cfg["mask_cls_weight"], mask_weight=cfg["mask_bce_weight"])

    pre, new = model.param_groups()
    print(f"  pretrained params: {sum(p.numel() for _, p in pre)/1e6:.1f}M @ lr {cfg['lr_pretrained']} | "
          f"new params: {sum(p.numel() for _, p in new)/1e6:.1f}M @ lr {cfg['lr_new']}")
    groups = [(pre, cfg["lr_pretrained"]), (new, cfg["lr_new"])] if pre else [(new, cfg["lr_new"])]
    best_model, history, best_m = run_training(tag, model, train_ds, dev_ds, cfg, loss_step, make_eval_stage2(num_classes),
                                               select_key="f1_score", param_groups=groups, stop_after_epochs=stop_after_epochs)
    if save_path:
        dev_f1_tta = -1.0
        if dev_ds is not None and len(dev_ds):
            from sklearn.metrics import classification_report, f1_score
            dl = DataLoader(dev_ds, batch_size=cfg["batch_size"] * 2, **LOADER_KW)
            p, y = predict_stage2(best_model, dl)
            print(classification_report(y, p.argmax(1), labels=list(range(num_classes)),
                                        target_names=train_ds.classes, digits=3, zero_division=0))
            p_tta, _ = predict_stage2(best_model, dl, tta_hemi_swap=True)
            dev_f1_tta = f1_score(y, p_tta.argmax(1), labels=list(range(num_classes)), average='macro', zero_division=0)
            print(f"Dev macro-F1 with hemisphere-swap TTA: {dev_f1_tta:.4f} (without: {best_m.get('f1_score', float('nan')):.4f})")
        torch.save({'model_type': 'mixvit', 'num_classes': num_classes, 'classes': train_ds.classes,
                    'state_dict': best_model.state_dict(), 'model_cfg': cfg,
                    'best_dev_f1': best_m.get('f1_score', -1), 'dev_f1_tta': dev_f1_tta, 'best_dev': best_m}, save_path)
        print(f"\nSUCCESS: Stage 2 Mix-ViT saved to {save_path}  (dev macro-F1={best_m.get('f1_score', float('nan')):.4f})")
    return best_model, best_m


if __name__ == "__main__":
    import argparse
    from config import STAGE2_RECIPES
    ap = argparse.ArgumentParser(description="Train the Stage 2 Mix-ViT")
    ap.add_argument("--recipe", default="full_100", choices=["full_100", "full_80"],
                    help="full_100: 100 epochs / patience 20; full_80: 80 epochs / patience 30")
    ap.add_argument("--stop-after", type=int, default=88,
                    help="stop after this many epochs, keeping the LR schedule of the recipe (final model: 88; 0 = run to the end)")
    a = ap.parse_args()
    train_stage2(STAGE2_RECIPES[a.recipe], stop_after_epochs=a.stop_after or None)
