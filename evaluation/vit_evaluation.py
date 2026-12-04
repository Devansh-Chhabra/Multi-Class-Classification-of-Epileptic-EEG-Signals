"""Step 5 - evaluate the Stage 2 Mix-ViT models on the held-out eval split and score the full two-stage cascade.

    python -m evaluation.vit_evaluation --model single|cv-v1|cv-v2

  * single : single Mix-ViT trained on the train split ("normalized" Mix-ViT)
  * cv-v1  : 5-fold ensemble, myoclonic patients forced into training ("legacy" Mix-ViT)
  * cv-v2  : 5-fold ensemble, spsz + mysz + tnsz patients forced into training ("legacy" Mix-ViT)"""
import os
import json
import numpy as np
import pandas as pd
import shutil
import torch
from sklearn.metrics import (accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score)
from torch.utils.data import DataLoader, Dataset
from calibration.gate_calibration_core import load_operating_point
from config import (CHECKPOINT_DIR,
    DEFAULT_SMOOTH_K,
    DEFAULT_TH_F1,
    DEFAULT_TH_F2,
    DEVICE,
    EVAL_CFG,
    EVAL_STAGE2_DIR,
    RESULTS_DIR,
    SEIZURE_CLASSES,
    STAGE2_CFG_CV,
    STAGE2_CKPT,
    STAGE2_IMG_SIZE,
    WINDOW_SIZE)
from models.architectures import build_mixvit, set_mixvit_variant, set_no_cls_swap
from preprocessing.data_split import assert_no_leakage
from training.engine import AMP_DTYPE, USE_AMP, hemisphere_swap, to_device_float


class PrebuiltEvalStage2Dataset(Dataset):
    def __init__(self, paths): self.paths = list(paths)
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx): return torch.from_numpy(np.load(self.paths[idx])).float()

def _operating_points():
    """(TH_F2, TH_F1, SMOOTH_K) from the saved gate calibrations (same defaults as the original notebooks)."""
    op2, op1 = load_operating_point("f2"), load_operating_point("f1")
    th_f2 = float(op2.get("gate_threshold_full_dev", DEFAULT_TH_F2)) if op2 else float(DEFAULT_TH_F2)
    th_f1 = float(op1.get("gate_threshold_full_dev", DEFAULT_TH_F1)) if op1 else float(DEFAULT_TH_F1)
    smooth_k = int(op2.get("gate_smooth_k", DEFAULT_SMOOTH_K)) if op2 else int(DEFAULT_SMOOTH_K)
    return th_f2, th_f1, smooth_k

def infer_single_split():
    """Run the single best-dev Mix-ViT once over the pre-built eval Stage-2 tensors and cache the class probabilities."""
    set_mixvit_variant("normalized")
    CLASSES = sorted(SEIZURE_CLASSES)
    EVAL_DIR = os.path.join(RESULTS_DIR, "final_cascade_eval_trainonly")
    os.makedirs(EVAL_DIR, exist_ok=True)

    # 1. Stage 2 checkpoint (single model) + Stage 1 eval predictions / operating points (all local)
    s2_local = STAGE2_CKPT
    if not os.path.exists(s2_local):
        raise FileNotFoundError(f"{s2_local} not found. Train the Mix-ViT first (python main.py train-vit).")
    print(f"[Stage 2] stage2_vit.pth ready: {os.path.getsize(s2_local)/1e6:.1f} MB")

    eval_s1_csv = os.path.join(EVAL_DIR, "eval_stage1_window_predictions.csv")
    shutil.copy2(os.path.join(RESULTS_DIR, "eval_stage1_window_predictions.csv"), eval_s1_csv)
    TH_F2, TH_F1, SMOOTH_K = _operating_points()
    print(f"[Stage 1] Operating points -> Dev-F2: k={SMOOTH_K}, th={TH_F2:.2f} | Dev-F1: k={SMOOTH_K}, th={TH_F1:.2f}")

    # 2. Parse Eval CSV & compute 0-based per-recording seizure chunk index
    df_eval = pd.read_csv(eval_s1_csv)
    prob_smooth = df_eval["gate_prob"].to_numpy(dtype=np.float64)
    bin_vals = df_eval["true_binary"].astype(str).str.strip().str.lower()
    type_vals = df_eval["true_type"].fillna("0_bckg").astype(str).str.strip().str.lower()
    is_bckg_row = bin_vals.isin(["0", "0_bckg", "bckg", "false"]) | type_vals.isin(["", "nan", "none", "0", "0_bckg", "bckg"])
    y_true_str = np.where(is_bckg_row, "0_bckg", type_vals)
    is_seiz = (y_true_str != "0_bckg")
    is_bckg = ~is_seiz
    mask_f2 = (prob_smooth >= TH_F2)
    mask_f1 = (prob_smooth >= TH_F1)
    assert np.all(mask_f1 <= mask_f2), "th=0.87 windows must be a strict subset of th=0.78 windows"

    rec_col = df_eval["rec"].to_numpy() if "rec" in df_eval.columns else pd.factorize(df_eval["stem"])[0]
    order = np.lexsort((df_eval["t_start"].to_numpy(dtype=np.float64), rec_col))
    tb_sorted = (df_eval["true_binary"].to_numpy(dtype=np.int64)[order] == 1).astype(np.int64)
    rec_sorted = rec_col[order]
    grp_start = np.r_[True, rec_sorted[1:] != rec_sorted[:-1]]
    csum = np.cumsum(tb_sorted)
    offsets = np.maximum.accumulate(np.where(grp_start, csum - tb_sorted, 0))
    seiz_chunk_idx = np.empty(len(df_eval), dtype=np.int64)
    seiz_chunk_idx[order] = csum - offsets - 1
    win_global_idx = np.rint(df_eval["t_start"].to_numpy(dtype=np.float64) / WINDOW_SIZE).astype(np.int64)

    # 3. Index pre-built Stage-2 tensors
    if not EVAL_STAGE2_DIR or not os.path.isdir(EVAL_STAGE2_DIR):
        raise FileNotFoundError(f"EVAL_STAGE2_DIR not found for 'eval': {EVAL_STAGE2_DIR}")
    EVAL_CHK_INDEX, EVAL_WIN_INDEX = {}, {}
    for dirpath, _, filenames in os.walk(EVAL_STAGE2_DIR, followlinks=True):
        for fn in filenames:
            if not fn.lower().endswith(".npy"): continue
            fp = os.path.join(dirpath, fn)
            base = os.path.splitext(fn)[0]
            if "_s2_chk" in base:
                stem_key, tail = base.rsplit("_s2_chk", 1)
                if tail.isdigit(): EVAL_CHK_INDEX[(stem_key, int(tail))] = fp
            elif "_" in base:
                stem_key, tail = base.rsplit("_", 1)
                if tail.startswith("w") and tail[1:].isdigit(): EVAL_WIN_INDEX[(stem_key, int(tail[1:]))] = fp
                elif tail.isdigit(): EVAL_WIN_INDEX[(stem_key, int(tail))] = fp
    print(f"[Eval Dataset 'eval'] Indexed {len(EVAL_CHK_INDEX):,} '_s2_chk' files | {len(EVAL_WIN_INDEX):,} window-indexed files")

    stems_arr = df_eval["stem"].astype(str).to_numpy()
    resolved_paths = [None] * len(df_eval)
    label_mismatches = 0
    for i in range(len(df_eval)):
        st, fp = stems_arr[i], None
        if is_seiz[i]:
            fp = EVAL_CHK_INDEX.get((st, int(seiz_chunk_idx[i])))
            if fp is None: fp = EVAL_WIN_INDEX.get((st, int(win_global_idx[i])))
            if fp is not None:
                parent_cls = os.path.basename(os.path.dirname(fp)).lower()
                if parent_cls in CLASSES and parent_cls != y_true_str[i]: label_mismatches += 1
        else:
            fp = EVAL_WIN_INDEX.get((st, int(win_global_idx[i])))
        resolved_paths[i] = fp

    has_npy = np.array([p is not None for p in resolved_paths], dtype=bool)
    n_seiz_matched = int((is_seiz & has_npy).sum())
    print(f"[Pre-Built Match] Seizure windows matched: {n_seiz_matched:,} / {is_seiz.sum():,} | "
          f"Gate-FP background matched: {int((is_bckg & mask_f2 & has_npy).sum()):,} / {(is_bckg & mask_f2).sum():,} | "
          f"Label mismatches: {label_mismatches}")
    assert n_seiz_matched == int(is_seiz.sum()), f"Missing {int(is_seiz.sum()) - n_seiz_matched:,} Stage-2 seizure .npy files!"
    assert label_mismatches == 0, f"Found {label_mismatches} class-folder mismatches!"
    _sample_tns = np.load(resolved_paths[int(np.where(is_seiz)[0][0])])
    assert _sample_tns.shape == (3, STAGE2_IMG_SIZE, STAGE2_IMG_SIZE), f"Unexpected tensor shape: {_sample_tns.shape}"

    need_indices = np.where((mask_f2 | is_seiz) & has_npy)[0]
    print(f"[Eval Window Counts] Total={len(df_eval):,} | True Bckg={is_bckg.sum():,} | True Seiz={is_seiz.sum():,}\n"
          f"  -> Gate @ th={TH_F2:.2f}: {mask_f2.sum():,} (TP={(mask_f2 & is_seiz).sum():,}, FP={(mask_f2 & is_bckg).sum():,}, FN={(~mask_f2 & is_seiz).sum():,})\n"
          f"  -> Gate @ th={TH_F1:.2f}: {mask_f1.sum():,} (TP={(mask_f1 & is_seiz).sum():,}, FP={(mask_f1 & is_bckg).sum():,}, FN={(~mask_f1 & is_seiz).sum():,})\n"
          f"  -> Stage-2 GPU batch: {len(need_indices):,} windows")

    # 4. Load the single best-dev Mix-ViT (checkpoint is a dict, not a raw state_dict)
    ck = torch.load(s2_local, map_location=DEVICE, weights_only=False)
    assert list(ck["classes"]) == CLASSES, f"Class order mismatch: {ck['classes']} vs {CLASSES}"
    print(f"[Stage 2] ckpt: best_dev_f1={ck.get('best_dev_f1'):.4f} | dev_f1_tta={ck.get('dev_f1_tta'):.4f}")
    model = build_mixvit(ck["num_classes"], ck["model_cfg"], pretrained=False).to(DEVICE)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    sorted_order = np.argsort([resolved_paths[i] for i in need_indices])
    sorted_orig_indices = need_indices[sorted_order]
    sorted_paths = [resolved_paths[i] for i in sorted_orig_indices]
    union_loader = DataLoader(PrebuiltEvalStage2Dataset(sorted_paths), batch_size=ck["model_cfg"]["batch_size"] * 2,
                              shuffle=False, num_workers=2, pin_memory=torch.cuda.is_available())

    use_tta = bool(EVAL_CFG.get("tta_hemi_swap") is True)   # False: matches previous evaluations
    all_probs = []
    with torch.no_grad():
        for xb in union_loader:
            x = to_device_float(xb)
            with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                p = torch.softmax(model(x)[0].float(), dim=1)
                if use_tta:
                    p = 0.5 * (p + torch.softmax(model(hemisphere_swap(x))[0].float(), dim=1))
            all_probs.append(p.cpu().numpy())

    s2_probs_full = np.zeros((len(df_eval), len(CLASSES)), dtype=np.float32)
    s2_has_tensor = np.zeros(len(df_eval), dtype=bool)
    s2_probs_full[sorted_orig_indices] = np.concatenate(all_probs, axis=0)
    s2_has_tensor[sorted_orig_indices] = True

    cache_npz = os.path.join(EVAL_DIR, "stage2_trainonly_inference_cache.npz")
    np.savez_compressed(cache_npz, s2_probs_full=s2_probs_full, s2_has_tensor=s2_has_tensor,
                        y_true_str=y_true_str, prob_smooth=prob_smooth, TH_F2=TH_F2, TH_F1=TH_F1, SMOOTH_K=SMOOTH_K)
    print(f"[Stage 2] Inference complete and cached to {cache_npz}")

def score_single_split():
    """Score Stage 2 (cascade / oracle) and the end-to-end cascade for the Dev-F2 and Dev-F1 operating points."""
    CLASSES = sorted(SEIZURE_CLASSES)
    CASCADE_CLASSES = ["0_bckg"] + CLASSES
    RELIABLE_5_CLASSES = ["absz", "cpsz", "fnsz", "gnsz", "tcsz"]
    EVAL_DIR = os.path.join(RESULTS_DIR, "final_cascade_eval_trainonly")

    PRIOR_TAU = 0.0
    TRAIN_DEV_COUNTS = np.array([377, 14238, 63545, 40206, 648, 1019, 2112, 315], dtype=np.float64)

    df_eval = pd.read_csv(os.path.join(EVAL_DIR, "eval_stage1_window_predictions.csv"))
    cache = np.load(os.path.join(EVAL_DIR, "stage2_trainonly_inference_cache.npz"), allow_pickle=True)
    s2_probs_full = cache["s2_probs_full"].astype(np.float64)
    s2_has_tensor = cache["s2_has_tensor"] if "s2_has_tensor" in cache else (s2_probs_full.sum(axis=1) > 0)
    y_true_str  = cache["y_true_str"]
    prob_smooth = cache["prob_smooth"]
    TH_F2 = float(cache["TH_F2"]); TH_F1 = float(cache["TH_F1"]); SMOOTH_K = int(cache["SMOOTH_K"])

    if PRIOR_TAU > 0.0:
        priors = (TRAIN_DEV_COUNTS / TRAIN_DEV_COUNTS.sum()) ** PRIOR_TAU
        adj = np.where(s2_has_tensor[:, None], s2_probs_full / priors[None, :], 0.0)
        denom = adj.sum(axis=1, keepdims=True)
        s2_probs_full = np.where(denom > 0, adj / np.maximum(denom, 1e-12), 0.0)

    raw_argmax_cls = np.array([CLASSES[i] for i in s2_probs_full.argmax(axis=1)])
    s2_pred_cls = np.where(s2_has_tensor, raw_argmax_cls, "0_bckg_fp")   # untensored gate-FP bckg -> "0_bckg_fp"
    s2_max_conf = s2_probs_full.max(axis=1)

    is_seiz = (y_true_str != "0_bckg")
    is_bckg = ~is_seiz
    mask_f2 = (prob_smooth >= TH_F2)
    mask_f1 = (prob_smooth >= TH_F1)

    def score_seizure_subset(y_true, y_pred, y_probs, subset_name):
        present_gt  = [c for c in CLASSES if (y_true == c).any()]
        rel_present = [c for c in RELIABLE_5_CLASSES if (y_true == c).any()]
        pr, rc, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
        pred_cnt = [int((y_pred == c).sum()) for c in CLASSES]
        aucs = []
        for idx_c, c in enumerate(CLASSES):
            yb = (y_true == c).astype(int)
            aucs.append(float(roc_auc_score(yb, y_probs[:, idx_c])) if 0 < yb.sum() < len(yb) else np.nan)
        per_cls = pd.DataFrame({"support": sup, "pred_count": pred_cnt, "precision": pr, "recall": rc, "f1": f1, "roc_auc": aucs}, index=CLASSES)
        return {
            "name": subset_name, "n": int(len(y_true)),
            "accuracy": float((y_pred == y_true).mean()),
            "macro_f1_present": float(f1_score(y_true, y_pred, labels=present_gt, average="macro", zero_division=0)),
            "macro_f1_reliable_5cls": float(f1_score(y_true, y_pred, labels=rel_present, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, labels=present_gt, average="weighted", zero_division=0)),
            "per_class": per_cls,
        }

    oracle_res = score_seizure_subset(
        y_true_str[is_seiz], s2_pred_cls[is_seiz], s2_probs_full[is_seiz],
        f"STAGE 2 Alone -- Seizure Type on ALL True Seizure Windows (Oracle) (n = {is_seiz.sum():,})")

    def evaluate_full_cascade(op_label, th, gate_mask):
        tp_gate = gate_mask & is_seiz
        fn_gate = (~gate_mask) & is_seiz
        fp_gate = gate_mask & is_bckg
        tn_gate = (~gate_mask) & is_bckg

        cascade_s2_res = score_seizure_subset(
            y_true_str[tp_gate], s2_pred_cls[tp_gate], s2_probs_full[tp_gate],
            f"STAGE 2 -- Seizure Type on Windows Passed by Gate (Cascade) (n = {tp_gate.sum():,})")

        n_seiz_total    = int(is_seiz.sum())
        n_det_and_right = int((tp_gate & (s2_pred_cls == y_true_str)).sum())
        n_det_and_wrong = int((tp_gate & (s2_pred_cls != y_true_str)).sum())
        n_missed_gate   = int(fn_gate.sum())
        assert n_det_and_right + n_det_and_wrong + n_missed_gate == n_seiz_total

        y_pred_9cls = np.where(gate_mask, s2_pred_cls, "0_bckg")
        present_gt_9 = [c for c in CASCADE_CLASSES if (y_true_str == c).any()]
        display_9    = CASCADE_CLASSES + (["0_bckg_fp"] if (y_pred_9cls == "0_bckg_fp").any() else [])
        pr9, rc9, f1_9, sup9 = precision_recall_fscore_support(y_true_str, y_pred_9cls, labels=display_9, zero_division=0)
        pred9 = [int((y_pred_9cls == c).sum()) for c in display_9]
        per_cls_9 = pd.DataFrame({"support": sup9, "pred_count": pred9, "precision": pr9, "recall": rc9, "f1": f1_9}, index=display_9)

        acc_9      = float(accuracy_score(y_true_str, y_pred_9cls))
        bal_acc_9  = float(balanced_accuracy_score(y_true_str, y_pred_9cls))
        macro_f1_9 = float(f1_score(y_true_str, y_pred_9cls, labels=present_gt_9, average="macro", zero_division=0))
        bckg_spec  = float(tn_gate.sum() / is_bckg.sum())
        total_hrs  = (len(df_eval) * WINDOW_SIZE) / 3600.0
        fa_per_24h = float((fp_gate.sum() / total_hrs) * 24.0)

        rng = np.random.default_rng(42)
        recs = df_eval["rec"].to_numpy()
        unique_recs = np.unique(recs)
        rec_to_idx = {r: np.where(recs == r)[0] for r in unique_recs}
        boot_e2e_seiz_acc, boot_macro9 = [], []
        for _ in range(EVAL_CFG.get("n_bootstrap", 1000)):
            b_recs = rng.choice(unique_recs, size=len(unique_recs), replace=True)
            b_idx = np.concatenate([rec_to_idx[r] for r in b_recs])
            yt_b, yp_b = y_true_str[b_idx], y_pred_9cls[b_idx]
            seiz_b = (yt_b != "0_bckg")
            if seiz_b.any():
                boot_e2e_seiz_acc.append(float((yp_b[seiz_b] == yt_b[seiz_b]).mean()))
            boot_macro9.append(float(f1_score(yt_b, yp_b, labels=present_gt_9, average="macro", zero_division=0)))

        print("\n" + "=" * 90)
        print(f"OPERATING POINT: {op_label} (k = {SMOOTH_K}, th = {th:.2f}, prior_tau = {PRIOR_TAU:.2f})")
        print("=" * 90)
        print(f"\n1. {cascade_s2_res['name']}")
        print(f"   Cascade Stage-2 Accuracy    : {cascade_s2_res['accuracy']*100:.2f}% ({n_det_and_right:,} / {tp_gate.sum():,})")
        print(f"   Cascade Macro-F1 (present)  : {cascade_s2_res['macro_f1_present']:.4f} | Macro-F1 (reliable 5-cls): {cascade_s2_res['macro_f1_reliable_5cls']:.4f}")
        print(cascade_s2_res["per_class"].round(4).to_string())
        print(f"\n2. {oracle_res['name']}")
        print(f"   Oracle Stage-2 Accuracy     : {oracle_res['accuracy']*100:.2f}% ({int((s2_pred_cls[is_seiz] == y_true_str[is_seiz]).sum()):,} / {n_seiz_total:,})")
        print(f"   Oracle Macro-F1 (present)   : {oracle_res['macro_f1_present']:.4f} | Macro-F1 (reliable 5-cls): {oracle_res['macro_f1_reliable_5cls']:.4f}")
        print(oracle_res["per_class"].round(4).to_string())
        print(f"\n3. END-TO-END CASCADE PERFORMANCE (True Seizure Windows n = {n_seiz_total:,} | All Eval Windows N = {len(df_eval):,})")
        print(f"   Total True Seizure Windows                               : {n_seiz_total:,} (100.00%)")
        print(f"   - Correctly Detected (by Stage 1) & Classified (Stage 2) : {n_det_and_right:,} ({n_det_and_right/n_seiz_total*100:.2f}%)  [95% CI: {np.percentile(boot_e2e_seiz_acc, 2.5)*100:.2f}% - {np.percentile(boot_e2e_seiz_acc, 97.5)*100:.2f}%]")
        print(f"   - Passed by Stage 1, Wrong Seizure Class by Stage 2      : {n_det_and_wrong:,} ({n_det_and_wrong/n_seiz_total*100:.2f}%)")
        print(f"   - Missed by Gatekeeper (Filtered / FN)                   : {n_missed_gate:,} ({n_missed_gate/n_seiz_total*100:.2f}%)")
        print(f"   Full 9-Class Accuracy: {acc_9*100:.2f}% | Balanced Acc: {bal_acc_9*100:.2f}% | 9-Class Macro-F1: {macro_f1_9:.4f} [{np.percentile(boot_macro9, 2.5):.4f}, {np.percentile(boot_macro9, 97.5):.4f}]")
        print(f"   Background Specificity: {bckg_spec*100:.2f}% ({tn_gate.sum():,}/{is_bckg.sum():,}) | False Alarms / 24h: {fa_per_24h:.2f}")
        print("\n   Full End-to-End Per-Class Breakdown:")
        print(per_cls_9.round(4).to_string())

        row_summary = {
            "operating_point": op_label, "threshold": th,
            "gate_passed_total": int(gate_mask.sum()),
            "compute_skipped_pct": round((1.0 - gate_mask.mean()) * 100.0, 2),
            "gate_tp_seiz": int(tp_gate.sum()), "gate_fn_seiz": n_missed_gate, "gate_fp_bckg": int(fp_gate.sum()),
            "s2_cascade_acc_pct": round(cascade_s2_res["accuracy"] * 100.0, 2),
            "s2_cascade_macro_f1": round(cascade_s2_res["macro_f1_present"], 4),
            "s2_oracle_acc_pct": round(oracle_res["accuracy"] * 100.0, 2),
            "s2_oracle_macro_f1": round(oracle_res["macro_f1_present"], 4),
            "e2e_det_and_cls_pct": round(n_det_and_right / n_seiz_total * 100.0, 2),
            "e2e_det_and_cls_ci_lo_pct": round(float(np.percentile(boot_e2e_seiz_acc, 2.5)) * 100.0, 2),
            "e2e_det_and_cls_ci_hi_pct": round(float(np.percentile(boot_e2e_seiz_acc, 97.5)) * 100.0, 2),
            "e2e_det_wrong_cls_pct": round(n_det_and_wrong / n_seiz_total * 100.0, 2),
            "e2e_missed_gate_pct": round(n_missed_gate / n_seiz_total * 100.0, 2),
            "e2e_9cls_acc_pct": round(acc_9 * 100.0, 2),
            "e2e_9cls_balanced_acc_pct": round(bal_acc_9 * 100.0, 2),
            "e2e_9cls_macro_f1": round(macro_f1_9, 4),
            "e2e_9cls_macro_f1_ci_lo": round(float(np.percentile(boot_macro9, 2.5)), 4),
            "e2e_9cls_macro_f1_ci_hi": round(float(np.percentile(boot_macro9, 97.5)), 4),
            "bckg_specificity_pct": round(bckg_spec * 100.0, 2),
            "fa_per_24h": round(fa_per_24h, 2),
        }
        return row_summary, cascade_s2_res["per_class"], per_cls_9, y_pred_9cls

    sum_f2, s2_cls_f2, e2e_cls_f2, pred_f2 = evaluate_full_cascade("Dev-F2 (High-Recall Cascade)", TH_F2, mask_f2)
    sum_f1, s2_cls_f1, e2e_cls_f1, pred_f1 = evaluate_full_cascade("Dev-F1 (High-Precision / Low-Compute)", TH_F1, mask_f1)

    comp_df = pd.DataFrame([sum_f2, sum_f1]).set_index("operating_point")
    print("\n" + "=" * 90)
    print("SIDE-BY-SIDE OPERATING-POINT COMPARISON TABLE (SINGLE-SPLIT MIX-ViT, TRAIN-ONLY, 88 EPOCHS)")
    print("=" * 90)
    print(comp_df.to_string())

    # ---- Save artifacts locally (isolated folder) ----
    comp_df.to_csv(os.path.join(EVAL_DIR, "operating_point_comparison.csv"))
    s2_cls_f2.to_csv(os.path.join(EVAL_DIR, "cascade_stage2_per_class_th078.csv"))
    s2_cls_f1.to_csv(os.path.join(EVAL_DIR, "cascade_stage2_per_class_th087.csv"))
    oracle_res["per_class"].to_csv(os.path.join(EVAL_DIR, "oracle_stage2_per_class.csv"))
    e2e_cls_f2.to_csv(os.path.join(EVAL_DIR, "e2e_per_class_th078.csv"))
    e2e_cls_f1.to_csv(os.path.join(EVAL_DIR, "e2e_per_class_th087.csv"))
    pd.DataFrame({"stem": df_eval["stem"], "rec": df_eval["rec"], "t_start": df_eval["t_start"],
                  "y_true": y_true_str, "s2_pred": s2_pred_cls, "s2_has_tensor": s2_has_tensor,
                  "gate_prob": prob_smooth, "pred_9cls_th078": pred_f2, "pred_9cls_th087": pred_f1}
                 ).to_csv(os.path.join(EVAL_DIR, "window_level_predictions.csv"), index=False)
    with open(os.path.join(EVAL_DIR, "summary.json"), "w") as f:
        json.dump({"model": "mixvit_single_split_trainonly_88ep", "tta": False, "prior_tau": PRIOR_TAU,
                   "smooth_k": SMOOTH_K, "th_f2": TH_F2, "th_f1": TH_F1,
                   "dev_f2": sum_f2, "dev_f1": sum_f1}, f, indent=2)
    print(f"\nSaved all result files to {EVAL_DIR}")

def _infer_cv_ensemble(EVAL_DIR_NAME, CKPT_TAG, CACHE_NAME):
    """Soft-voting 5-fold Mix-ViT ensemble: one GPU pass over the pre-built eval Stage-2 tensors, cached to disk."""
    set_mixvit_variant("legacy")
    CLASSES = sorted(SEIZURE_CLASSES)  # ['absz', 'cpsz', 'fnsz', 'gnsz', 'mysz', 'spsz', 'tcsz', 'tnsz']
    EVAL_DIR = os.path.join(RESULTS_DIR, EVAL_DIR_NAME)
    os.makedirs(EVAL_DIR, exist_ok=True)

    # 2. Locate all 5 Stage 2 best_weights checkpoints + Stage 1 Eval predictions & operating points (all local)
    ckpt_paths = {}
    for fold in range(5):
        fname = f"cv_mixvit_full_nocls{CKPT_TAG}_f{fold}_best_weights.pth"
        dst = os.path.join(CHECKPOINT_DIR, fname)
        if not os.path.exists(dst):
            raise FileNotFoundError(f"{dst} not found. Train the CV folds first (python main.py cv ...).")
        ckpt_paths[fold] = dst
        print(f"[Stage 2] Fold {fold} ready: {os.path.getsize(dst)/1e6:.1f} MB")

    eval_s1_csv = os.path.join(EVAL_DIR, "eval_stage1_window_predictions.csv")
    shutil.copy2(os.path.join(RESULTS_DIR, "eval_stage1_window_predictions.csv"), eval_s1_csv)

    TH_F2, TH_F1, SMOOTH_K = _operating_points()
    print(f"[Stage 1] Operating points -> Dev-F2: k={SMOOTH_K}, th={TH_F2:.2f} | Dev-F1: k={SMOOTH_K}, th={TH_F1:.2f}")

    # 3. Parse Eval CSV & Compute Seizure-Window Chunk Indices (matching process_single_file)
    df_eval = pd.read_csv(eval_s1_csv)
    prob_smooth = df_eval["gate_prob"].to_numpy(dtype=np.float64)

    bin_vals = df_eval["true_binary"].astype(str).str.strip().str.lower()
    type_vals = df_eval["true_type"].fillna("0_bckg").astype(str).str.strip().str.lower()
    is_bckg_row = bin_vals.isin(["0", "0_bckg", "bckg", "false"]) | type_vals.isin(["", "nan", "none", "0", "0_bckg", "bckg"])
    y_true_str = np.where(is_bckg_row, "0_bckg", type_vals)

    is_seiz = (y_true_str != "0_bckg")
    is_bckg = ~is_seiz
    mask_f2 = (prob_smooth >= TH_F2)
    mask_f1 = (prob_smooth >= TH_F1)
    assert np.all(mask_f1 <= mask_f2), "th=0.87 windows must be a strict subset of th=0.78 windows"

    # Reconstruct 0-based seizure-chunk index per recording (exact match to enumerate(seiz_chunks))
    rec_col = df_eval["rec"].to_numpy() if "rec" in df_eval.columns else pd.factorize(df_eval["stem"])[0]
    order = np.lexsort((df_eval["t_start"].to_numpy(dtype=np.float64), rec_col))
    tb_sorted = (df_eval["true_binary"].to_numpy(dtype=np.int64)[order] == 1).astype(np.int64)
    rec_sorted = rec_col[order]
    grp_start = np.r_[True, rec_sorted[1:] != rec_sorted[:-1]]
    csum = np.cumsum(tb_sorted)
    offsets = np.maximum.accumulate(np.where(grp_start, csum - tb_sorted, 0))
    seiz_chunk_idx = np.empty(len(df_eval), dtype=np.int64)
    seiz_chunk_idx[order] = csum - offsets - 1
    win_global_idx = np.rint(df_eval["t_start"].to_numpy(dtype=np.float64) / WINDOW_SIZE).astype(np.int64)

    # 4. Index Pre-Built Stage-2 .npy Tensors Directly from EVAL_STAGE2_DIR
    if not EVAL_STAGE2_DIR or not os.path.isdir(EVAL_STAGE2_DIR):
        raise FileNotFoundError(
            f"EVAL_STAGE2_DIR not found for dataset slug 'eval': {EVAL_STAGE2_DIR}"
        )

    EVAL_CHK_INDEX = {}  # (stem, chunk_idx) -> filepath  [from {stem}_s2_chk{chunk_idx}.npy]
    EVAL_WIN_INDEX = {}  # (stem, win_idx)   -> filepath  [fallback if global window index used]

    for dirpath, _, filenames in os.walk(EVAL_STAGE2_DIR, followlinks=True):
        for fn in filenames:
            if not fn.lower().endswith(".npy"):
                continue
            fp = os.path.join(dirpath, fn)
            base = os.path.splitext(fn)[0]
            if "_s2_chk" in base:
                stem_key, tail = base.rsplit("_s2_chk", 1)
                if tail.isdigit():
                    EVAL_CHK_INDEX[(stem_key, int(tail))] = fp
            elif "_" in base:
                stem_key, tail = base.rsplit("_", 1)
                if tail.startswith("w") and tail[1:].isdigit():
                    EVAL_WIN_INDEX[(stem_key, int(tail[1:]))] = fp
                elif tail.isdigit():
                    EVAL_WIN_INDEX[(stem_key, int(tail))] = fp

    print(
        f"[Eval Dataset 'eval'] Indexed {len(EVAL_CHK_INDEX):,} '_s2_chk' .npy files | "
        f"{len(EVAL_WIN_INDEX):,} window-indexed .npy files from {EVAL_STAGE2_DIR}"
    )
    if len(EVAL_CHK_INDEX) == 0 and len(EVAL_WIN_INDEX) == 0:
        raise FileNotFoundError(
            f"No pre-built Stage-2 .npy tensors found inside {EVAL_STAGE2_DIR} (slug='eval')."
        )

    # Resolve .npy filepath for each Eval row
    stems_arr = df_eval["stem"].astype(str).to_numpy()
    resolved_paths = [None] * len(df_eval)
    label_mismatches = 0

    for i in range(len(df_eval)):
        st = stems_arr[i]
        fp = None
        if is_seiz[i]:
            fp = EVAL_CHK_INDEX.get((st, int(seiz_chunk_idx[i])))
            if fp is None:
                fp = EVAL_WIN_INDEX.get((st, int(win_global_idx[i])))
            if fp is not None:
                parent_cls = os.path.basename(os.path.dirname(fp)).lower()
                if parent_cls in CLASSES and parent_cls != y_true_str[i]:
                    label_mismatches += 1
        else:
            fp = EVAL_WIN_INDEX.get((st, int(win_global_idx[i])))
        resolved_paths[i] = fp

    has_npy = np.array([p is not None for p in resolved_paths], dtype=bool)
    n_seiz_matched = int((is_seiz & has_npy).sum())
    print(f"[Pre-Built Match] True Seizure windows matched: {n_seiz_matched:,} / {is_seiz.sum():,} | Label mismatches: {label_mismatches}")

    if n_seiz_matched < int(is_seiz.sum()):
        missing_examples = [
            f"{stems_arr[i]}_s2_chk{seiz_chunk_idx[i]}.npy ({y_true_str[i]})"
            for i in np.where(is_seiz & ~has_npy)[0][:5]
        ]
        raise FileNotFoundError(
            f"Missing {int(is_seiz.sum()) - n_seiz_matched:,} pre-built Stage-2 .npy seizure tensors in 'eval'! "
            f"Examples: {missing_examples}"
        )
    assert label_mismatches == 0, f"Found {label_mismatches} class-folder mismatches between CSV and .npy paths!"

    # Verify first tensor shape & scaling
    _sample_tns = np.load(resolved_paths[int(np.where(is_seiz)[0][0])])
    print(f"[Tensor Check] shape={_sample_tns.shape}, dtype={_sample_tns.dtype}, min={_sample_tns.min():.4f}, max={_sample_tns.max():.4f}")
    assert _sample_tns.shape == (3, STAGE2_IMG_SIZE, STAGE2_IMG_SIZE), f"Unexpected Stage-2 tensor shape: {_sample_tns.shape}"

    need_indices = np.where((mask_f2 | is_seiz) & has_npy)[0]
    print(
        f"[Eval Window Counts] Total={len(df_eval):,} | True Bckg={is_bckg.sum():,} | True Seiz={is_seiz.sum():,}\n"
        f"  -> Gate passed @ th={TH_F2:.2f}: {mask_f2.sum():,} (TP={(mask_f2 & is_seiz).sum():,}, FP={(mask_f2 & is_bckg).sum():,}, FN={(~mask_f2 & is_seiz).sum():,})\n"
        f"  -> Gate passed @ th={TH_F1:.2f}: {mask_f1.sum():,} (TP={(mask_f1 & is_seiz).sum():,}, FP={(mask_f1 & is_bckg).sum():,}, FN={(~mask_f1 & is_seiz).sum():,})\n"
        f"  -> Stage-2 GPU batch (pre-built .npy tensors): {len(need_indices):,} windows ({(1 - len(need_indices)/len(df_eval))*100:.2f}% skipped)"
    )

    # 5. Load 5-Fold Mix-ViT Soft-Voting Ensemble & Run Single GPU Inference Pass
    set_no_cls_swap(True)
    s2_cfg = {**STAGE2_CFG_CV, "no_cls_swap": True}
    ensemble_models = []
    for fold in range(5):
        m = build_mixvit(len(CLASSES), s2_cfg, pretrained=False).to(DEVICE)
        m.load_state_dict(torch.load(ckpt_paths[fold], map_location=DEVICE, weights_only=False))
        m.eval()
        ensemble_models.append(m)
    print(f"[Stage 2] Loaded {len(ensemble_models)}-fold Mix-ViT ensemble onto {DEVICE}.")

    # Sort by file path for sequential disk reads, then scatter back to original row indices
    sorted_order = np.argsort([resolved_paths[i] for i in need_indices])
    sorted_orig_indices = need_indices[sorted_order]
    sorted_paths = [resolved_paths[i] for i in sorted_orig_indices]

    union_loader = DataLoader(
        PrebuiltEvalStage2Dataset(sorted_paths),
        batch_size=STAGE2_CFG_CV["batch_size"] * 2,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    use_tta = bool(EVAL_CFG.get("tta_hemi_swap") is True)
    all_probs = []
    with torch.no_grad():
        for xb in union_loader:
            x = to_device_float(xb)
            with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                p_ens = sum(
                    0.5 * (torch.softmax(m(x)[0].float(), dim=1) + torch.softmax(m(hemisphere_swap(x))[0].float(), dim=1))
                    if use_tta else torch.softmax(m(x)[0].float(), dim=1)
                    for m in ensemble_models
                ) / len(ensemble_models)
            all_probs.append(p_ens.cpu().numpy())

    s2_probs_full = np.zeros((len(df_eval), len(CLASSES)), dtype=np.float32)
    s2_probs_full[sorted_orig_indices] = np.concatenate(all_probs, axis=0)

    cache_npz = os.path.join(EVAL_DIR, CACHE_NAME)
    np.savez_compressed(
        cache_npz,
        s2_probs_full=s2_probs_full,
        y_true_str=y_true_str,
        prob_smooth=prob_smooth,
        TH_F2=TH_F2,
        TH_F1=TH_F1,
        SMOOTH_K=SMOOTH_K,
    )
    print(f"[Stage 2] Inference complete and cached to {cache_npz}")

def score_cv_ensemble_v1():
    """Score the v1 5-fold ensemble: cascade Stage 2, oracle Stage 2 and end-to-end cascade for Dev-F2 vs Dev-F1."""
    CLASSES = sorted(SEIZURE_CLASSES)
    CASCADE_CLASSES = ["0_bckg"] + CLASSES
    RELIABLE_5_CLASSES = ["absz", "cpsz", "fnsz", "gnsz", "tcsz"]
    EVAL_DIR = os.path.join(RESULTS_DIR, "final_cascade_eval_v1")

    df_eval = pd.read_csv(os.path.join(EVAL_DIR, "eval_stage1_window_predictions.csv"))
    cache = np.load(os.path.join(EVAL_DIR, "stage2_v1_union_inference_cache.npz"), allow_pickle=True)
    s2_probs_full = cache["s2_probs_full"]
    y_true_str    = cache["y_true_str"]
    prob_smooth   = cache["prob_smooth"]
    TH_F2         = float(cache["TH_F2"])
    TH_F1         = float(cache["TH_F1"])
    SMOOTH_K      = int(cache["SMOOTH_K"])

    s2_pred_cls = np.array([CLASSES[i] for i in s2_probs_full.argmax(axis=1)])
    s2_max_conf = s2_probs_full.max(axis=1)

    is_seiz = (y_true_str != "0_bckg")
    is_bckg = ~is_seiz
    mask_f2 = (prob_smooth >= TH_F2)
    mask_f1 = (prob_smooth >= TH_F1)

    def score_seizure_subset(y_true, y_pred, subset_name):
        present = [c for c in CLASSES if (y_true == c).any()]
        rel_present = [c for c in RELIABLE_5_CLASSES if (y_true == c).any()]
        pr, rc, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=present, zero_division=0)
        per_cls = pd.DataFrame({"support": sup, "precision": pr, "recall": rc, "f1": f1}, index=present)
        return {
            "name": subset_name,
            "n": int(len(y_true)),
            "accuracy": float((y_pred == y_true).mean()),
            "macro_f1_present": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
            "macro_f1_reliable_5cls": float(f1_score(y_true, y_pred, labels=rel_present, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)),
            "per_class": per_cls,
        }

    # Block 2 (Threshold-Independent): STAGE 2 Alone -- ALL True Seizure Windows (Oracle)
    oracle_res = score_seizure_subset(
        y_true_str[is_seiz],
        s2_pred_cls[is_seiz],
        f"STAGE 2 (v1) Alone -- Seizure Type on ALL True Seizure Windows (Oracle) (n = {is_seiz.sum():,})",
    )

    def evaluate_full_cascade(op_label, th, gate_mask):
        tp_gate = gate_mask & is_seiz
        fn_gate = (~gate_mask) & is_seiz
        fp_gate = gate_mask & is_bckg
        tn_gate = (~gate_mask) & is_bckg

        # Block 1: STAGE 2 -- Seizure Type on Windows Passed by Gate (Cascade)
        cascade_s2_res = score_seizure_subset(
            y_true_str[tp_gate],
            s2_pred_cls[tp_gate],
            f"STAGE 2 (v1) -- Seizure Type on Windows Passed by Gate (Cascade) (n = {tp_gate.sum():,})",
        )

        # Block 3: END-TO-END CASCADE PERFORMANCE
        n_seiz_total    = int(is_seiz.sum())
        n_det_and_right = int((tp_gate & (s2_pred_cls == y_true_str)).sum())
        n_det_and_wrong = int((tp_gate & (s2_pred_cls != y_true_str)).sum())
        n_missed_gate   = int(fn_gate.sum())
        assert n_det_and_right + n_det_and_wrong + n_missed_gate == n_seiz_total

        y_pred_9cls = np.where(gate_mask, s2_pred_cls, "0_bckg")
        present_9 = [c for c in CASCADE_CLASSES if (y_true_str == c).any() or (y_pred_9cls == c).any()]
        pr9, rc9, f1_9, sup9 = precision_recall_fscore_support(y_true_str, y_pred_9cls, labels=present_9, zero_division=0)
        per_cls_9 = pd.DataFrame({"support": sup9, "precision": pr9, "recall": rc9, "f1": f1_9}, index=present_9)

        acc_9      = float(accuracy_score(y_true_str, y_pred_9cls))
        bal_acc_9  = float(balanced_accuracy_score(y_true_str, y_pred_9cls))
        macro_f1_9 = float(f1_score(y_true_str, y_pred_9cls, labels=present_9, average="macro", zero_division=0))
        bckg_spec  = float(tn_gate.sum() / is_bckg.sum())
        total_hrs  = (len(df_eval) * WINDOW_SIZE) / 3600.0
        fa_per_24h = float((fp_gate.sum() / total_hrs) * 24.0)

        # Recording-level bootstrap 95% CI (n=1000)
        rng = np.random.default_rng(42)
        recs = df_eval["rec"].to_numpy()
        unique_recs = np.unique(recs)
        rec_to_idx = {r: np.where(recs == r)[0] for r in unique_recs}
        boot_e2e_seiz_acc, boot_macro9 = [], []
        for _ in range(EVAL_CFG.get("n_bootstrap", 1000)):
            b_recs = rng.choice(unique_recs, size=len(unique_recs), replace=True)
            b_idx = np.concatenate([rec_to_idx[r] for r in b_recs])
            yt_b, yp_b = y_true_str[b_idx], y_pred_9cls[b_idx]
            seiz_b = (yt_b != "0_bckg")
            if seiz_b.any():
                boot_e2e_seiz_acc.append(float((yp_b[seiz_b] == yt_b[seiz_b]).mean()))
            boot_macro9.append(float(f1_score(yt_b, yp_b, labels=present_9, average="macro", zero_division=0)))

        print("\n" + "=" * 90)
        print(f"[v1 ENSEMBLE] OPERATING POINT: {op_label} (k = {SMOOTH_K}, th = {th:.2f})")
        print("=" * 90)

        print(f"\n1. {cascade_s2_res['name']}")
        print(f"   Cascade Stage-2 Accuracy    : {cascade_s2_res['accuracy']*100:.2f}% ({n_det_and_right:,} / {tp_gate.sum():,})")
        print(f"   Cascade Macro-F1 (present)  : {cascade_s2_res['macro_f1_present']:.4f} | Macro-F1 (reliable 5-cls): {cascade_s2_res['macro_f1_reliable_5cls']:.4f}")
        print(cascade_s2_res["per_class"].round(4).to_string())

        print(f"\n2. {oracle_res['name']}")
        print(f"   Oracle Stage-2 Accuracy     : {oracle_res['accuracy']*100:.2f}% ({int((s2_pred_cls[is_seiz] == y_true_str[is_seiz]).sum()):,} / {n_seiz_total:,})")
        print(f"   Oracle Macro-F1 (present)   : {oracle_res['macro_f1_present']:.4f} | Macro-F1 (reliable 5-cls): {oracle_res['macro_f1_reliable_5cls']:.4f}")
        print(oracle_res["per_class"].round(4).to_string())

        print(f"\n3. END-TO-END CASCADE PERFORMANCE (True Seizure Windows n = {n_seiz_total:,} | All Eval Windows N = {len(df_eval):,})")
        print(f"   Total True Seizure Windows                               : {n_seiz_total:,} (100.00%)")
        print(f"   - Correctly Detected (by Stage 1) & Classified (Stage 2) : {n_det_and_right:,} ({n_det_and_right/n_seiz_total*100:.2f}%)  [95% CI: {np.percentile(boot_e2e_seiz_acc, 2.5)*100:.2f}% - {np.percentile(boot_e2e_seiz_acc, 97.5)*100:.2f}%]")
        print(f"   - Passed by Stage 1, Wrong Seizure Class by Stage 2      : {n_det_and_wrong:,} ({n_det_and_wrong/n_seiz_total*100:.2f}%)")
        print(f"   - Missed by Gatekeeper (Filtered / FN)                   : {n_missed_gate:,} ({n_missed_gate/n_seiz_total*100:.2f}%)")
        print(f"   Full 9-Class Accuracy: {acc_9*100:.2f}% | Balanced Acc: {bal_acc_9*100:.2f}% | 9-Class Macro-F1: {macro_f1_9:.4f} [{np.percentile(boot_macro9, 2.5):.4f}, {np.percentile(boot_macro9, 97.5):.4f}]")
        print(f"   Background Specificity: {bckg_spec*100:.2f}% ({tn_gate.sum():,}/{is_bckg.sum():,}) | False Alarms / 24h: {fa_per_24h:.2f}")
        print("\n   Full 9-Class Per-Class Breakdown:")
        print(per_cls_9.round(4).to_string())

        row_summary = {
            "operating_point": op_label,
            "threshold": th,
            "gate_passed_total": int(gate_mask.sum()),
            "compute_skipped_pct": round((1.0 - gate_mask.mean()) * 100.0, 2),
            "gate_tp_seiz": int(tp_gate.sum()),
            "gate_fn_seiz": n_missed_gate,
            "gate_fp_bckg": int(fp_gate.sum()),
            "s2_cascade_acc_pct": round(cascade_s2_res["accuracy"] * 100.0, 2),
            "s2_cascade_macro_f1": round(cascade_s2_res["macro_f1_present"], 4),
            "s2_oracle_acc_pct": round(oracle_res["accuracy"] * 100.0, 2),
            "s2_oracle_macro_f1": round(oracle_res["macro_f1_present"], 4),
            "e2e_det_and_cls_pct": round(n_det_and_right / n_seiz_total * 100.0, 2),
            "e2e_det_wrong_cls_pct": round(n_det_and_wrong / n_seiz_total * 100.0, 2),
            "e2e_missed_gate_pct": round(n_missed_gate / n_seiz_total * 100.0, 2),
            "e2e_9cls_acc_pct": round(acc_9 * 100.0, 2),
            "e2e_9cls_macro_f1": round(macro_f1_9, 4),
            "bckg_specificity_pct": round(bckg_spec * 100.0, 2),
            "fa_per_24h": round(fa_per_24h, 2),
        }
        return row_summary, cascade_s2_res["per_class"], per_cls_9, y_pred_9cls

    sum_f2, s2_cls_f2, e2e_cls_f2, pred_f2 = evaluate_full_cascade("Dev-F2 (High-Recall Cascade)", TH_F2, mask_f2)
    sum_f1, s2_cls_f1, e2e_cls_f1, pred_f1 = evaluate_full_cascade("Dev-F1 (High-Precision / Low-Compute)", TH_F1, mask_f1)

    comp_df = pd.DataFrame([sum_f2, sum_f1]).set_index("operating_point")
    print("\n" + "=" * 90)
    print("SIDE-BY-SIDE OPERATING-POINT COMPARISON TABLE (v1 5-FOLD MIX-ViT ENSEMBLE)")
    print("=" * 90)
    print(comp_df.to_string())

    # Save evaluation tables and predictions locally
    df_out = df_eval.copy()
    for i, c in enumerate(CLASSES):
        df_out[f"s2_v1_ens_prob_{c}"] = s2_probs_full[:, i]
    df_out["s2_v1_ens_oracle_or_gated_pred"] = s2_pred_cls
    df_out["s2_v1_ens_max_conf"] = s2_max_conf
    df_out["cascade_v1_pred_f2_th078"] = pred_f2
    df_out["cascade_v1_pred_f1_th087"] = pred_f1

    out_files = {
        "eval_cascade_v1_5fold_ensemble_predictions.csv": df_out,
        "eval_cascade_v1_operating_point_comparison.csv": comp_df,
        "eval_s2_v1_oracle_per_class.csv": oracle_res["per_class"],
        "eval_s2_v1_cascade_per_class_f2_th078.csv": s2_cls_f2,
        "eval_s2_v1_cascade_per_class_f1_th087.csv": s2_cls_f1,
        "eval_e2e_v1_9cls_per_class_f2_th078.csv": e2e_cls_f2,
        "eval_e2e_v1_9cls_per_class_f1_th087.csv": e2e_cls_f1,
    }
    saved_paths = []
    for fn, table in out_files.items():
        fp = os.path.join(EVAL_DIR, fn)
        table.to_csv(fp, index=(fn != "eval_cascade_v1_5fold_ensemble_predictions.csv"))
        saved_paths.append(fp)

    json_fp = os.path.join(EVAL_DIR, "eval_cascade_v1_5fold_ensemble_summary.json")
    with open(json_fp, "w") as f:
        json.dump({"Oracle_Stage2_v1": {k: v for k, v in oracle_res.items() if k != "per_class"}, "Dev_F2": sum_f2, "Dev_F1": sum_f1}, f, indent=2)
    saved_paths.append(json_fp)

def score_cv_ensemble_v2():
    """Score the v2 5-fold ensemble: cascade Stage 2, oracle Stage 2 and end-to-end cascade for Dev-F2 vs Dev-F1."""
    CLASSES = sorted(SEIZURE_CLASSES)
    CASCADE_CLASSES = ["0_bckg"] + CLASSES
    V2_RELIABLE_CLASSES = ["absz", "cpsz", "fnsz", "gnsz", "tcsz"]
    EVAL_DIR = os.path.join(RESULTS_DIR, "final_cascade_eval")

    df_eval = pd.read_csv(os.path.join(EVAL_DIR, "eval_stage1_window_predictions.csv"))
    cache = np.load(os.path.join(EVAL_DIR, "stage2_union_inference_cache.npz"), allow_pickle=True)
    s2_probs_full = cache["s2_probs_full"]
    y_true_str    = cache["y_true_str"]
    prob_smooth   = cache["prob_smooth"]
    TH_F2         = float(cache["TH_F2"])
    TH_F1         = float(cache["TH_F1"])
    SMOOTH_K      = int(cache["SMOOTH_K"])

    s2_pred_cls = np.array([CLASSES[i] for i in s2_probs_full.argmax(axis=1)])
    s2_max_conf = s2_probs_full.max(axis=1)

    is_seiz = (y_true_str != "0_bckg")
    is_bckg = ~is_seiz
    mask_f2 = (prob_smooth >= TH_F2)
    mask_f1 = (prob_smooth >= TH_F1)

    def score_seizure_subset(y_true, y_pred, subset_name):
        present = [c for c in CLASSES if (y_true == c).any()]
        rel_present = [c for c in V2_RELIABLE_CLASSES if (y_true == c).any()]
        pr, rc, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=present, zero_division=0)
        per_cls = pd.DataFrame({"support": sup, "precision": pr, "recall": rc, "f1": f1}, index=present)
        return {
            "name": subset_name,
            "n": int(len(y_true)),
            "accuracy": float((y_pred == y_true).mean()),
            "macro_f1_present": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
            "macro_f1_v2_5classes": float(f1_score(y_true, y_pred, labels=rel_present, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)),
            "per_class": per_cls,
        }

    # Block 2 (Threshold-Independent): STAGE 2 Alone -- ALL True Seizure Windows (Oracle)
    oracle_res = score_seizure_subset(
        y_true_str[is_seiz],
        s2_pred_cls[is_seiz],
        f"STAGE 2 Alone -- Seizure Type on ALL True Seizure Windows (Oracle) (n = {is_seiz.sum():,})",
    )

    def evaluate_full_cascade(op_label, th, gate_mask):
        tp_gate = gate_mask & is_seiz
        fn_gate = (~gate_mask) & is_seiz
        fp_gate = gate_mask & is_bckg
        tn_gate = (~gate_mask) & is_bckg

        # Block 1: STAGE 2 -- Seizure Type on Windows Passed by Gate (Cascade)
        cascade_s2_res = score_seizure_subset(
            y_true_str[tp_gate],
            s2_pred_cls[tp_gate],
            f"STAGE 2 -- Seizure Type on Windows Passed by Gate (Cascade) (n = {tp_gate.sum():,})",
        )

        # Block 3: END-TO-END CASCADE PERFORMANCE
        n_seiz_total    = int(is_seiz.sum())
        n_det_and_right = int((tp_gate & (s2_pred_cls == y_true_str)).sum())
        n_det_and_wrong = int((tp_gate & (s2_pred_cls != y_true_str)).sum())
        n_missed_gate   = int(fn_gate.sum())
        assert n_det_and_right + n_det_and_wrong + n_missed_gate == n_seiz_total

        y_pred_9cls = np.where(gate_mask, s2_pred_cls, "0_bckg")
        present_9 = [c for c in CASCADE_CLASSES if (y_true_str == c).any() or (y_pred_9cls == c).any()]
        pr9, rc9, f1_9, sup9 = precision_recall_fscore_support(y_true_str, y_pred_9cls, labels=present_9, zero_division=0)
        per_cls_9 = pd.DataFrame({"support": sup9, "precision": pr9, "recall": rc9, "f1": f1_9}, index=present_9)

        acc_9      = float(accuracy_score(y_true_str, y_pred_9cls))
        bal_acc_9  = float(balanced_accuracy_score(y_true_str, y_pred_9cls))
        macro_f1_9 = float(f1_score(y_true_str, y_pred_9cls, labels=present_9, average="macro", zero_division=0))
        bckg_spec  = float(tn_gate.sum() / is_bckg.sum())
        total_hrs  = (len(df_eval) * WINDOW_SIZE) / 3600.0
        fa_per_24h = float((fp_gate.sum() / total_hrs) * 24.0)

        # Recording-level bootstrap 95% CI (n=1000)
        rng = np.random.default_rng(42)
        recs = df_eval["rec"].to_numpy()
        unique_recs = np.unique(recs)
        rec_to_idx = {r: np.where(recs == r)[0] for r in unique_recs}
        boot_e2e_seiz_acc, boot_macro9 = [], []
        for _ in range(EVAL_CFG.get("n_bootstrap", 1000)):
            b_recs = rng.choice(unique_recs, size=len(unique_recs), replace=True)
            b_idx = np.concatenate([rec_to_idx[r] for r in b_recs])
            yt_b, yp_b = y_true_str[b_idx], y_pred_9cls[b_idx]
            seiz_b = (yt_b != "0_bckg")
            if seiz_b.any():
                boot_e2e_seiz_acc.append(float((yp_b[seiz_b] == yt_b[seiz_b]).mean()))
            boot_macro9.append(float(f1_score(yt_b, yp_b, labels=present_9, average="macro", zero_division=0)))

        print("\n" + "=" * 90)
        print(f"OPERATING POINT: {op_label} (k = {SMOOTH_K}, th = {th:.2f})")
        print("=" * 90)

        print(f"\n1. {cascade_s2_res['name']}")
        print(f"   Cascade Stage-2 Accuracy  : {cascade_s2_res['accuracy']*100:.2f}% ({n_det_and_right:,} / {tp_gate.sum():,})")
        print(f"   Cascade Macro-F1 (present): {cascade_s2_res['macro_f1_present']:.4f} | Macro-F1 (v2 5-cls): {cascade_s2_res['macro_f1_v2_5classes']:.4f}")
        print(cascade_s2_res["per_class"].round(4).to_string())

        print(f"\n2. {oracle_res['name']}")
        print(f"   Oracle Stage-2 Accuracy   : {oracle_res['accuracy']*100:.2f}% ({int((s2_pred_cls[is_seiz] == y_true_str[is_seiz]).sum()):,} / {n_seiz_total:,})")
        print(f"   Oracle Macro-F1 (present) : {oracle_res['macro_f1_present']:.4f} | Macro-F1 (v2 5-cls): {oracle_res['macro_f1_v2_5classes']:.4f}")
        print(oracle_res["per_class"].round(4).to_string())

        print(f"\n3. END-TO-END CASCADE PERFORMANCE (True Seizure Windows n = {n_seiz_total:,} | All Eval Windows N = {len(df_eval):,})")
        print(f"   Total True Seizure Windows                               : {n_seiz_total:,} (100.00%)")
        print(f"   - Correctly Detected (by Stage 1) & Classified (Stage 2) : {n_det_and_right:,} ({n_det_and_right/n_seiz_total*100:.2f}%)  [95% CI: {np.percentile(boot_e2e_seiz_acc, 2.5)*100:.2f}% - {np.percentile(boot_e2e_seiz_acc, 97.5)*100:.2f}%]")
        print(f"   - Passed by Stage 1, Wrong Seizure Class by Stage 2      : {n_det_and_wrong:,} ({n_det_and_wrong/n_seiz_total*100:.2f}%)")
        print(f"   - Missed by Gatekeeper (Filtered / FN)                   : {n_missed_gate:,} ({n_missed_gate/n_seiz_total*100:.2f}%)")
        print(f"   Full 9-Class Accuracy: {acc_9*100:.2f}% | Balanced Acc: {bal_acc_9*100:.2f}% | 9-Class Macro-F1: {macro_f1_9:.4f} [{np.percentile(boot_macro9, 2.5):.4f}, {np.percentile(boot_macro9, 97.5):.4f}]")
        print(f"   Background Specificity: {bckg_spec*100:.2f}% ({tn_gate.sum():,}/{is_bckg.sum():,}) | False Alarms / 24h: {fa_per_24h:.2f}")
        print("\n   Full 9-Class Per-Class Breakdown:")
        print(per_cls_9.round(4).to_string())

        row_summary = {
            "operating_point": op_label,
            "threshold": th,
            "gate_passed_total": int(gate_mask.sum()),
            "compute_skipped_pct": round((1.0 - gate_mask.mean()) * 100.0, 2),
            "gate_tp_seiz": int(tp_gate.sum()),
            "gate_fn_seiz": n_missed_gate,
            "gate_fp_bckg": int(fp_gate.sum()),
            "s2_cascade_acc_pct": round(cascade_s2_res["accuracy"] * 100.0, 2),
            "s2_cascade_macro_f1": round(cascade_s2_res["macro_f1_present"], 4),
            "s2_oracle_acc_pct": round(oracle_res["accuracy"] * 100.0, 2),
            "s2_oracle_macro_f1": round(oracle_res["macro_f1_present"], 4),
            "e2e_det_and_cls_pct": round(n_det_and_right / n_seiz_total * 100.0, 2),
            "e2e_det_wrong_cls_pct": round(n_det_and_wrong / n_seiz_total * 100.0, 2),
            "e2e_missed_gate_pct": round(n_missed_gate / n_seiz_total * 100.0, 2),
            "e2e_9cls_acc_pct": round(acc_9 * 100.0, 2),
            "e2e_9cls_macro_f1": round(macro_f1_9, 4),
            "bckg_specificity_pct": round(bckg_spec * 100.0, 2),
            "fa_per_24h": round(fa_per_24h, 2),
        }
        return row_summary, cascade_s2_res["per_class"], per_cls_9, y_pred_9cls

    sum_f2, s2_cls_f2, e2e_cls_f2, pred_f2 = evaluate_full_cascade("Dev-F2 (High-Recall Cascade)", TH_F2, mask_f2)
    sum_f1, s2_cls_f1, e2e_cls_f1, pred_f1 = evaluate_full_cascade("Dev-F1 (High-Precision / Low-Compute)", TH_F1, mask_f1)

    comp_df = pd.DataFrame([sum_f2, sum_f1]).set_index("operating_point")
    print("\n" + "=" * 90)
    print("SIDE-BY-SIDE OPERATING-POINT COMPARISON TABLE (5-FOLD MIX-ViT ENSEMBLE)")
    print("=" * 90)
    print(comp_df.to_string())

    # Save all evaluation tables and predictions locally
    df_out = df_eval.copy()
    for i, c in enumerate(CLASSES):
        df_out[f"s2_ens_prob_{c}"] = s2_probs_full[:, i]
    df_out["s2_ens_oracle_or_gated_pred"] = s2_pred_cls
    df_out["s2_ens_max_conf"] = s2_max_conf
    df_out["cascade_pred_f2_th078"] = pred_f2
    df_out["cascade_pred_f1_th087"] = pred_f1

    out_files = {
        "eval_cascade_5fold_ensemble_predictions.csv": df_out,
        "eval_cascade_operating_point_comparison.csv": comp_df,
        "eval_s2_oracle_per_class.csv": oracle_res["per_class"],
        "eval_s2_cascade_per_class_f2_th078.csv": s2_cls_f2,
        "eval_s2_cascade_per_class_f1_th087.csv": s2_cls_f1,
        "eval_e2e_9cls_per_class_f2_th078.csv": e2e_cls_f2,
        "eval_e2e_9cls_per_class_f1_th087.csv": e2e_cls_f1,
    }
    saved_paths = []
    for fn, table in out_files.items():
        fp = os.path.join(EVAL_DIR, fn)
        table.to_csv(fp, index=(fn != "eval_cascade_5fold_ensemble_predictions.csv"))
        saved_paths.append(fp)

    json_fp = os.path.join(EVAL_DIR, "eval_cascade_5fold_ensemble_summary.json")
    with open(json_fp, "w") as f:
        json.dump({"Oracle_Stage2": {k: v for k, v in oracle_res.items() if k != "per_class"}, "Dev_F2": sum_f2, "Dev_F1": sum_f1}, f, indent=2)
    saved_paths.append(json_fp)

def evaluate_single_split():
    """Evaluate the single-split (train-only) Mix-ViT: inference + scoring."""
    assert_no_leakage()
    infer_single_split()
    score_single_split()

def evaluate_cv_ensemble(version="v2"):
    """Evaluate the 5-fold Mix-ViT ensemble.

    version "v1": folds with only the myoclonic patients forced into training (the model-selection folds).
    version "v2": folds with all three rare classes (spsz, mysz, tnsz) forced into training.
    """
    assert_no_leakage()
    if version == "v1":
        _infer_cv_ensemble("final_cascade_eval_v1", "", "stage2_v1_union_inference_cache.npz")
        score_cv_ensemble_v1()
    elif version == "v2":
        _infer_cv_ensemble("final_cascade_eval", "_v2", "stage2_union_inference_cache.npz")
        score_cv_ensemble_v2()
    else:
        raise ValueError(version)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Stage 2 / full-cascade evaluation on the eval split")
    ap.add_argument("--model", required=True, choices=["single", "cv-v1", "cv-v2"])
    a = ap.parse_args()
    if a.model == "single":
        evaluate_single_split()
    else:
        evaluate_cv_ensemble(a.model.split("-")[1])
