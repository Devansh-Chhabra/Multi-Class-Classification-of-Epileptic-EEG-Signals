"""Step 2 - train the Stage 1 binary gatekeeper CNN (background vs. seizure).

    python -m training.train_cnn"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from config import BINARY_CLASSES, DEVICE, GATE_THRESHOLD, STAGE1_CKPT, STAGE1_DEV_DIR, STAGE1_TRAIN_DIR
from evaluation.metrics import best_threshold, binary_metrics
from models.architectures import build_gatekeeper
from training.engine import AMP_DTYPE, NpyTensorDataset, USE_AMP, run_training, to_device_float


@torch.no_grad()
def predict_gate(model, loader):
    model.eval()
    probs, labels = [], []
    for xb, yb in loader:
        with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
            logits = model(to_device_float(xb))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy()); labels.append(yb.numpy())
    return np.concatenate(probs), np.concatenate(labels)

def eval_stage1(model, loader):
    p, y = predict_gate(model, loader)
    m = binary_metrics(y, p, 0.5)
    best = best_threshold(y, p, np.arange(0.05, 0.96, 0.05), "f1")
    m.update(best_f1=best['f1'], best_f1_threshold=best['threshold'])
    return m

def stage1_pos_weight(targets, mode):
    n_pos, n_neg = max(1, int((targets == 1).sum())), max(1, int((targets == 0).sum()))
    if mode == "none": return None
    return torch.tensor(float(np.clip(np.sqrt(n_neg / n_pos), 0.2, 5.0)), device=DEVICE)

def train_stage1(cfg, tag="stage1_gatekeeper", save_path=STAGE1_CKPT):
    train_ds = NpyTensorDataset(STAGE1_TRAIN_DIR, classes=BINARY_CLASSES)
    dev_ds = NpyTensorDataset(STAGE1_DEV_DIR, classes=BINARY_CLASSES) if os.path.exists(STAGE1_DEV_DIR) else None
    if len(train_ds) == 0:
        raise RuntimeError(f"Stage 1 train folder is empty ({STAGE1_TRAIN_DIR}).")
    print(f"Stage 1 [{cfg['backbone']}]: train {np.bincount(train_ds.targets, minlength=2)} (bckg, seiz) across "
          f"{len(set(train_ds.patients()))} patients; dev {np.bincount(dev_ds.targets, minlength=2) if dev_ds and len(dev_ds) else 'none'}")

    model = build_gatekeeper(cfg)
    pos_weight = stage1_pos_weight(train_ds.targets, cfg["pos_weight"])
    ls = cfg["label_smoothing"]

    def loss_step(m, x, y):
        logits = m(x).float()
        target = y.float() * (1 - ls) + 0.5 * ls
        return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight), {}

    backbone_p, head_p = model.param_groups()
    groups = [(backbone_p, cfg["lr"]), (head_p, cfg["lr"] * cfg["head_lr_mult"])]
    best_model, history, best_m = run_training(tag, model, train_ds, dev_ds, cfg, loss_step, eval_stage1,
                                               select_key="auprc", param_groups=groups, variant="v1")
    if save_path:
        new_sd = {k: v.detach().cpu() for k, v in best_model.state_dict().items()}
        ckpt = {
            'classes': train_ds.classes, 'state_dict': new_sd, 'model_cfg': cfg,
            'hyperparameters': {'dropout_rate': cfg['dropout']}, 'best_dev': best_m,
            'recommended_gate_threshold': float(best_m.get('best_f1_threshold', GATE_THRESHOLD)),
        }
        if os.path.exists(save_path):
            prev = torch.load(save_path, map_location="cpu", weights_only=False)
            same = prev.get('model_cfg') == cfg and prev['state_dict'].keys() == new_sd.keys() and \
                   all(torch.equal(prev['state_dict'][k], new_sd[k]) for k in new_sd)
            if same:
                ckpt.update({k: prev[k] for k in ('gate_threshold_full_dev', 'gate_smooth_k', 'gate_calibration') if k in prev})
        torch.save(ckpt, save_path)
        print(f"\nSUCCESS: Stage 1 gatekeeper saved to {save_path}  (dev AUPRC={best_m.get('auprc', float('nan')):.4f}, "
              f"AUROC={best_m.get('auroc', float('nan')):.4f}, best-F1={best_m.get('best_f1', float('nan')):.4f})")
    return best_model, best_m


if __name__ == "__main__":
    from config import STAGE1_CFG
    train_stage1(STAGE1_CFG)
