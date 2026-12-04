"""Step 4B - evaluate the calibrated Stage 1 gatekeeper CNN on the raw eval recordings (window + event level).

    python -m evaluation.cnn_evaluation [--objective f1|f2]"""
import os
import json
import numpy as np
import pandas as pd
import time
from sklearn.metrics import (average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve)
from calibration.gate_calibration_core import (find_triplets,
    gate_probs_for,
    iter_recordings,
    load_operating_point,
    load_stage1_model,
    window_starts,
    window_truth)
from config import BINARY_CLASSES, EVAL_CFG, RAW_EVAL_DIR, RESULTS_DIR, WINDOW_SIZE
from evaluation.metrics import (binary_counts,
    binary_from_counts,
    bootstrap_ci,
    event_counts,
    event_from_counts,
    fmt_ci,
    smooth_probs,
    windows_to_events)
from preprocessing.data_split import assert_no_leakage


def plot_confusion(y_true, y_pred, classes, title, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.4 + 1.1 * len(classes), 1.2 + 1.1 * len(classes)))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=9,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    return cm

def plot_roc_pr(y_true, probs, auroc, auprc, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fpr, tpr, _ = roc_curve(y_true, probs)
    prec, rec, _ = precision_recall_curve(y_true, probs)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].plot(fpr, tpr, lw=2, label=f"AUROC = {auroc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Stage 1 Gatekeeper — ROC Curve (Eval)"); axes[0].legend(loc="lower right"); axes[0].grid(alpha=0.3)

    axes[1].plot(rec, prec, lw=2, label=f"AUPRC = {auprc:.4f}")
    axes[1].set_xlabel("Recall (Sensitivity)"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Stage 1 Gatekeeper — PR Curve (Eval)"); axes[1].legend(loc="upper right"); axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)

def evaluate_stage1_only(objective="f1"):
    """Evaluate the Stage 1 gate on the raw eval recordings with the operating point calibrated for `objective`."""
    assert_no_leakage()
    s1_model, s1_ck = load_stage1_model()
    op = load_operating_point(objective)
    if op is not None:
        th, k = float(op['gate_threshold_full_dev']), int(op['gate_smooth_k'])
    else:
        if 'gate_threshold_full_dev' not in s1_ck:
            raise RuntimeError("Calibrated 'gate_threshold_full_dev' not found in stage1_gatekeeper.pth.")
        th = float(s1_ck['gate_threshold_full_dev'])
        k  = int(s1_ck.get('gate_smooth_k', 5))
    print(f"Stage 1 Gatekeeper CNN Eval Only | threshold={th:.2f}, smoothing={k} windows ({k * 2}s) [calibrated on full dev]")

    triplets, skipped = find_triplets(RAW_EVAL_DIR)
    print(f"Found {len(triplets)} valid recordings in {RAW_EVAL_DIR}" + (f" (skipped {skipped} incomplete)" if skipped else ""))
    if not triplets:
        raise FileNotFoundError(f"No valid (.edf, .csv_bi, .csv) triplets found in {RAW_EVAL_DIR}.")

    rows, recs, rec_rows, t0 = [], [], [], time.time()
    for i, (edf, csv_bi, csv), (sfreq, signals, seiz, mc) in iter_recordings(triplets):
        starts = window_starts(signals.shape[1], sfreq)
        if not starts:
            continue
        raw_p = gate_probs_for(s1_model, signals, sfreq, starts)
        sp = smooth_probs(raw_p, k)
        passed = sp >= th
        y_bin, y_type = window_truth(starts, seiz, mc)
        rec_id = len(recs)
        dur_sec = signals.shape[1] / sfreq

        for j, t in enumerate(starts):
            rows.append(dict(
                rec=rec_id,
                stem=edf.stem,
                patient=edf.stem.split('_')[0],
                t_start=float(t),
                true_binary=int(y_bin[j]),
                true_type=y_type[j],
                gate_prob_raw=float(raw_p[j]),
                gate_prob=float(sp[j]),
                gate_passed=bool(passed[j]),
            ))

        cnts = binary_counts(y_bin, passed)
        ev_cnts = event_counts(windows_to_events(passed, starts, WINDOW_SIZE), seiz, dur_sec)
        recs.append(dict(stem=edf.stem, counts=cnts, events=ev_cnts))

        m_rec = binary_from_counts(**cnts)
        ev_rec = event_from_counts(**ev_cnts)
        rec_rows.append(dict(
            rec=rec_id, stem=edf.stem, patient=edf.stem.split('_')[0],
            n_windows=len(starts), n_seiz_windows=int(y_bin.sum()), duration_sec=float(dur_sec),
            **cnts, **m_rec, **ev_cnts, **ev_rec,
        ))

        if (i + 1) % 25 == 0 or i + 1 == len(triplets):
            print(f"  [{i + 1}/{len(triplets)}] {(time.time() - t0) / 60:.1f} min")

    if not recs:
        raise RuntimeError("No eval recordings could be processed.")

    df = pd.DataFrame(rows)
    df_rec = pd.DataFrame(rec_rows)
    df.to_csv(os.path.join(RESULTS_DIR, "eval_stage1_window_predictions.csv"), index=False)
    df_rec.to_csv(os.path.join(RESULTS_DIR, "eval_stage1_recording_metrics.csv"), index=False)

    nb, R = EVAL_CFG['n_bootstrap'], len(recs)
    summary = dict(
        model="Stage1_GatekeeperCNN",
        backbone=s1_ck['model_cfg']['backbone'],
        pooling=s1_ck['model_cfg']['pooling'],
        gate_threshold=th,
        gate_smooth_k=k,
        n_recordings=R,
        n_patients=int(df['patient'].nunique()),
        n_windows=int(len(df)),
        n_bckg_windows=int((df['true_binary'] == 0).sum()),
        n_seiz_windows=int((df['true_binary'] == 1).sum()),
    )

    def _bin_stats(idx):
        c = {key: sum(recs[r]['counts'][key] for r in idx) for key in ('tp', 'fp', 'fn', 'tn')}
        return binary_from_counts(**c)

    tot_counts = {key: sum(recs[r]['counts'][key] for r in range(R)) for key in ('tp', 'fp', 'fn', 'tn')}
    s1 = _bin_stats(range(R))
    s1['auroc'] = float(roc_auc_score(df.true_binary, df.gate_prob)) if df.true_binary.nunique() == 2 else float('nan')
    s1['auprc'] = float(average_precision_score(df.true_binary, df.gate_prob)) if df.true_binary.nunique() == 2 else float('nan')
    s1['auroc_raw'] = float(roc_auc_score(df.true_binary, df.gate_prob_raw)) if df.true_binary.nunique() == 2 else float('nan')
    s1['auprc_raw'] = float(average_precision_score(df.true_binary, df.gate_prob_raw)) if df.true_binary.nunique() == 2 else float('nan')
    ci1 = bootstrap_ci(R, _bin_stats, n_boot=nb)

    print("\n" + "=" * 68)
    print(f"STAGE 1 CNN -- Seizure Detection on RAW EVAL ({R} recordings, {len(df)} windows: "
          f"{summary['n_bckg_windows']} bckg / {summary['n_seiz_windows']} seiz)")
    print("Window Level (95% CI over recordings):")
    print("=" * 68)
    for key in ('sensitivity', 'specificity', 'precision', 'f1', 'balanced_acc', 'accuracy'):
        print(f"{key:>13}: {fmt_ci(s1[key], ci1[key])} %")
    print(f"{'AUROC (sm)':>13}: {s1['auroc'] * 100:.2f} %   AUPRC (sm): {s1['auprc'] * 100:.2f} %")
    print(f"{'AUROC (raw)':>13}: {s1['auroc_raw'] * 100:.2f} %   AUPRC (raw): {s1['auprc_raw'] * 100:.2f} %")
    print(f"{'Counts':>13}: TP={tot_counts['tp']}, FP={tot_counts['fp']}, FN={tot_counts['fn']}, TN={tot_counts['tn']}")
    summary['stage1_window'] = dict(**s1, counts=tot_counts, ci=ci1)

    def _ev_stats(idx):
        c = {key: sum(recs[r]['events'][key] for r in idx) for key in ('n_true', 'n_detected', 'n_fa', 'hours')}
        return event_from_counts(**c)

    ev, ci_ev = _ev_stats(range(R)), bootstrap_ci(R, _ev_stats, n_boot=nb)
    n_events = sum(r['events']['n_true'] for r in recs)
    n_det    = sum(r['events']['n_detected'] for r in recs)
    n_fa     = sum(r['events']['n_fa'] for r in recs)
    hours    = sum(r['events']['hours'] for r in recs)
    print(f"\nEVENT Level (any-overlap): sensitivity {fmt_ci(ev['event_sensitivity'], ci_ev['event_sensitivity'])} % "
          f"({n_det}/{n_events} seizures) | false alarms {fmt_ci(ev['fa_per_24h'], ci_ev['fa_per_24h'], pct=False)} per 24 h "
          f"({n_fa} FAs over {hours:.1f} h)")
    print("=" * 68)
    summary['stage1_event'] = dict(**ev, ci=ci_ev, n_events=int(n_events), n_detected=int(n_det), n_fa=int(n_fa), hours=float(hours))

    plot_confusion(
        df.true_binary.to_numpy(),
        df.gate_passed.astype(int).to_numpy(),
        BINARY_CLASSES,
        f"Stage 1 CNN Eval (k={k}, th={th:.2f})",
        os.path.join(RESULTS_DIR, "confusion_stage1_eval.png"),
    )
    if df.true_binary.nunique() == 2:
        plot_roc_pr(
            df.true_binary.to_numpy(),
            df.gate_prob.to_numpy(),
            s1['auroc'],
            s1['auprc'],
            os.path.join(RESULTS_DIR, "roc_pr_stage1_eval.png"),
        )

    with open(os.path.join(RESULTS_DIR, "eval_stage1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    print(f"\nSaved eval_stage1_window_predictions.csv, eval_stage1_recording_metrics.csv, "
          f"eval_stage1_summary.json, and plots to {RESULTS_DIR}")
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Stage 1 CNN evaluation on the raw eval recordings")
    ap.add_argument("--objective", default="f1", choices=["f1", "f2"])
    evaluate_stage1_only(objective=ap.parse_args().objective)
