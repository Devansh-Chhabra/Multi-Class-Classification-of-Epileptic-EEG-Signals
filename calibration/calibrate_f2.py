"""Step 4A (F2) - re-select the gate operating point with the F2 objective from the saved dev table and re-score the saved eval
predictions (no GPU).  Needs `calibrate_f1` and `evaluation.cnn_evaluation` to have run first.

    python -m calibration.calibrate_f2"""
import os
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from calibration.gate_calibration_core import save_operating_point
from config import (BINARY_CLASSES,
    EVAL_CFG,
    RESULTS_DIR,
    STAGE1_CKPT,
    WINDOW_SIZE)
from evaluation.cnn_evaluation import plot_confusion, plot_roc_pr
from evaluation.metrics import (binary_counts,
    binary_from_counts,
    bootstrap_ci,
    event_counts,
    event_from_counts,
    fmt_ci,
    objective_score,
    smooth_probs,
    windows_to_events)


def recalibrate_and_eval_stage1(objective="f2"):
    """Re-select the gate operating point on the saved Dev table with a different objective and re-score the saved
    Eval predictions (no GPU needed). Requires `calibrate-gate --objective f1` and `eval-cnn` to have been run."""
    # 1. Load the already-computed Eval predictions (written by `eval-cnn`)
    eval_win_csv = os.path.join(RESULTS_DIR, "eval_stage1_window_predictions.csv")
    eval_rec_csv = os.path.join(RESULTS_DIR, "eval_stage1_recording_metrics.csv")
    dev_cal_csv  = os.path.join(RESULTS_DIR, "gate_calibration_full_dev.csv")

    if not os.path.exists(eval_win_csv):
        raise FileNotFoundError(f"Missing {eval_win_csv}. Run the Stage 1 CNN evaluation first (python main.py eval-cnn).")

    dur_by_rec = {}
    try:
        prev_rec_df = pd.read_csv(eval_rec_csv)
        dur_by_rec = dict(zip(prev_rec_df["rec"].astype(int), prev_rec_df["duration_sec"].astype(float)))
    except Exception:
        pass

    if not os.path.exists(dev_cal_csv):
        raise FileNotFoundError(f"Missing {dev_cal_csv}. Run the gate calibration first (python main.py calibrate-gate --objective f1).")

    dev_table = pd.read_csv(dev_cal_csv)
    df = pd.read_csv(eval_win_csv)
    print(f"Loaded {len(dev_table)} Dev calibration rows & {len(df)} Eval windows across {df['rec'].nunique()} recordings.\n")

    # Group windows once per recording for fast smoothing
    rec_groups = []
    for rec_id, grp in df.groupby("rec", sort=True):
        rec_id = int(rec_id)
        starts = grp["t_start"].to_numpy()
        y_bin  = grp["true_binary"].to_numpy(dtype=int)
        raw_p  = grp["gate_prob_raw"].to_numpy(dtype=np.float64)
        dur_sec = dur_by_rec.get(rec_id, float(len(starts) * WINDOW_SIZE))
        rec_groups.append(dict(
            rec=rec_id,
            stem=grp["stem"].iloc[0],
            patient=grp["patient"].iloc[0],
            starts=starts,
            y_bin=y_bin,
            raw_p=raw_p,
            true_events=windows_to_events(y_bin.astype(bool), starts, WINDOW_SIZE),
            duration_sec=dur_sec,
        ))

    def _eval_at(k, th):
        sm_list, pass_list, counts_list, ev_list = [], [], [], []
        for r in rec_groups:
            sp = smooth_probs(r["raw_p"], k)
            passed = sp >= th
            sm_list.append(sp)
            pass_list.append(passed)
            counts_list.append(binary_counts(r["y_bin"], passed))
            ev_list.append(event_counts(windows_to_events(passed, r["starts"], WINDOW_SIZE), r["true_events"], r["duration_sec"]))
        tot_c = {key: sum(c[key] for c in counts_list) for key in ("tp", "fp", "fn", "tn")}
        tot_e = {key: sum(e[key] for e in ev_list) for key in ("n_true", "n_detected", "n_fa", "hours")}
        return (
            binary_from_counts(**tot_c),
            event_from_counts(**tot_e),
            tot_c,
            tot_e,
            np.concatenate(sm_list),
            np.concatenate(pass_list),
            counts_list,
            ev_list,
        )

    # 2. Compare candidate Dev objectives without touching GPU
    print(f"{'Objective':<12} | {'k':>2} | {'Th':>5} | {'Dev F1':>7} | {'Dev Sens':>8} | "
          f"{'Eval Sens':>9} | {'Eval Spec':>9} | {'Eval Prec':>9} | {'Eval F1':>7} | {'EvSens':>7} | {'FA/24h':>7}")
    print("-" * 112)
    selected_row = None
    for cand_obj in ("f1", "f2", "sens>=0.65", "sens>=0.70", "sens>=0.75"):
        scores = [objective_score(row, cand_obj) for _, row in dev_table.iterrows()]
        best_dev = dev_table.iloc[int(np.argmax(scores))]
        k_c, th_c = int(best_dev["smooth_k"]), float(best_dev["threshold"])
        wm_c, em_c, _, _, _, _, _, _ = _eval_at(k_c, th_c)
        mark = " <-- selected" if cand_obj == objective else ""
        print(f"{cand_obj:<12} | {k_c:>2} | {th_c:>5.2f} | {best_dev['f1']*100:>6.2f}% | {best_dev['sensitivity']*100:>7.2f}% | "
              f"{wm_c['sensitivity']*100:>8.2f}% | {wm_c['specificity']*100:>8.2f}% | {wm_c['precision']*100:>8.2f}% | "
              f"{wm_c['f1']*100:>6.2f}% | {em_c['event_sensitivity']*100:>6.2f}% | {em_c['fa_per_24h']:>7.2f}{mark}")
        if cand_obj == objective:
            selected_row = best_dev

    if selected_row is None:
        scores = [objective_score(row, objective) for _, row in dev_table.iterrows()]
        selected_row = dev_table.iloc[int(np.argmax(scores))]

    # 3. Recompute full metrics, CIs, CSVs, and plots for the selected objective
    k_sel  = int(selected_row["smooth_k"])
    th_sel = float(selected_row["threshold"])
    s1, ev, tot_counts, tot_ev, sm_all, pass_all, counts_list, ev_list = _eval_at(k_sel, th_sel)

    nb, R = EVAL_CFG["n_bootstrap"], len(rec_groups)
    ci1 = bootstrap_ci(
        R,
        lambda idx: binary_from_counts(**{key: sum(counts_list[r][key] for r in idx) for key in ("tp", "fp", "fn", "tn")}),
        n_boot=nb,
    )
    ci_ev = bootstrap_ci(
        R,
        lambda idx: event_from_counts(**{key: sum(ev_list[r][key] for r in idx) for key in ("n_true", "n_detected", "n_fa", "hours")}),
        n_boot=nb,
    )

    s1["auroc"] = float(roc_auc_score(df.true_binary, sm_all)) if df.true_binary.nunique() == 2 else float("nan")
    s1["auprc"] = float(average_precision_score(df.true_binary, sm_all)) if df.true_binary.nunique() == 2 else float("nan")
    s1["auroc_raw"] = float(roc_auc_score(df.true_binary, df.gate_prob_raw)) if df.true_binary.nunique() == 2 else float("nan")
    s1["auprc_raw"] = float(average_precision_score(df.true_binary, df.gate_prob_raw)) if df.true_binary.nunique() == 2 else float("nan")

    print("\n" + "=" * 68)
    print(f"STAGE 1 CNN -- Re-Calibrated Eval ({objective}: k={k_sel}, th={th_sel:.2f})")
    print(f"{R} recordings, {len(df)} windows ({int((df.true_binary == 0).sum())} bckg / {int((df.true_binary == 1).sum())} seiz)")
    print("Window Level (95% CI over recordings):")
    print("=" * 68)
    for key in ("sensitivity", "specificity", "precision", "f1", "f2", "balanced_acc", "accuracy"):
        print(f"{key:>13}: {fmt_ci(s1[key], ci1[key])} %")
    print(f"{'AUROC (sm)':>13}: {s1['auroc'] * 100:.2f} %   AUPRC (sm): {s1['auprc'] * 100:.2f} %")
    print(f"{'AUROC (raw)':>13}: {s1['auroc_raw'] * 100:.2f} %   AUPRC (raw): {s1['auprc_raw'] * 100:.2f} %")
    print(f"{'Counts':>13}: TP={tot_counts['tp']}, FP={tot_counts['fp']}, FN={tot_counts['fn']}, TN={tot_counts['tn']}")
    print(f"\nEVENT Level (any-overlap): sensitivity {fmt_ci(ev['event_sensitivity'], ci_ev['event_sensitivity'])} % "
          f"({tot_ev['n_detected']}/{tot_ev['n_true']} seizures) | false alarms {fmt_ci(ev['fa_per_24h'], ci_ev['fa_per_24h'], pct=False)} per 24 h "
          f"({tot_ev['n_fa']} FAs over {tot_ev['hours']:.1f} h)")
    print("=" * 68)

    # Update stage1_gatekeeper.pth
    s1_ck = torch.load(STAGE1_CKPT, map_location="cpu", weights_only=False)
    s1_ck["gate_smooth_k"] = k_sel
    s1_ck["gate_threshold_full_dev"] = th_sel
    s1_ck["gate_calibration_objective"] = objective
    torch.save(s1_ck, STAGE1_CKPT)

    # Update window & recording CSVs
    df["gate_prob"] = sm_all
    df["gate_passed"] = pass_all
    df.to_csv(eval_win_csv, index=False)

    rec_rows = []
    for r, cnts, ev_cnts in zip(rec_groups, counts_list, ev_list):
        rec_rows.append(dict(
            rec=r["rec"], stem=r["stem"], patient=r["patient"],
            n_windows=len(r["starts"]), n_seiz_windows=int(r["y_bin"].sum()), duration_sec=float(r["duration_sec"]),
            **cnts, **binary_from_counts(**cnts), **ev_cnts, **event_from_counts(**ev_cnts),
        ))
    pd.DataFrame(rec_rows).to_csv(eval_rec_csv, index=False)

    # Regenerate plots & summary JSON
    plot_confusion(
        df.true_binary.to_numpy(),
        df.gate_passed.astype(int).to_numpy(),
        BINARY_CLASSES,
        f"Stage 1 CNN Eval ({objective}: k={k_sel}, th={th_sel:.2f})",
        os.path.join(RESULTS_DIR, "confusion_stage1_eval.png"),
    )
    if df.true_binary.nunique() == 2:
        plot_roc_pr(
            df.true_binary.to_numpy(),
            df.gate_prob.to_numpy(),
            s1["auroc"],
            s1["auprc"],
            os.path.join(RESULTS_DIR, "roc_pr_stage1_eval.png"),
        )

    summary = dict(
        model="Stage1_GatekeeperCNN",
        backbone=s1_ck["model_cfg"]["backbone"],
        pooling=s1_ck["model_cfg"]["pooling"],
        calibration_objective=objective,
        gate_threshold=th_sel,
        gate_smooth_k=k_sel,
        n_recordings=R,
        n_patients=int(df["patient"].nunique()),
        n_windows=int(len(df)),
        n_bckg_windows=int((df["true_binary"] == 0).sum()),
        n_seiz_windows=int((df["true_binary"] == 1).sum()),
        stage1_window=dict(**s1, counts=tot_counts, ci=ci1),
        stage1_event=dict(**ev, ci=ci_ev, n_events=int(tot_ev["n_true"]), n_detected=int(tot_ev["n_detected"]),
                          n_fa=int(tot_ev["n_fa"]), hours=float(tot_ev["hours"])),
    )
    with open(os.path.join(RESULTS_DIR, "eval_stage1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    save_operating_point(objective, k_sel, th_sel)
    return summary


if __name__ == "__main__":
    recalibrate_and_eval_stage1(objective="f2")
