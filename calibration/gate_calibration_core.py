"""Gate calibration core: full-recording helpers (windowing, truth labels, model loading), the F1 / F2 gate operating points
and the dev-set calibration of the smoothing window + threshold."""
import os
import hashlib
import json
import mne
import numpy as np
import pandas as pd
import pickle
import time
import torch
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from sklearn.metrics import average_precision_score, roc_auc_score
from config import (BINARY_CLASSES,
    CHECKPOINT_DIR,
    DEVICE,
    GATE_CALIB_CFG,
    GATE_THRESHOLD,
    GPU_BATCH,
    RAW_DEV_DIR,
    RESULTS_DIR,
    STAGE1_CFG,
    STAGE1_CKPT,
    STAGE2_CKPT,
    WINDOW_SIZE)
from evaluation.metrics import (binary_counts,
    binary_from_counts,
    event_counts,
    event_from_counts,
    objective_score,
    smooth_probs,
    windows_to_events)
from models.architectures import build_gatekeeper, build_mixvit
from preprocessing.edf_preprocessor import (_labels_overlapping_window,
    _load_binary_events,
    _load_multiclass_events,
    _windows_overlap,
    compute_bipolar_signals,
    resample_to_fs)
from preprocessing.tensor_builders import batched, build_gate_tensors_batch, build_stage2_tensors_batch
from training.engine import AMP_DTYPE, USE_AMP, hemisphere_swap


mne.set_log_level('WARNING')

def find_triplets(root):
    base_path = Path(root)
    valid, skipped = [], 0
    for edf in sorted(base_path.rglob('*.edf')):
        csv_bi = edf.with_suffix('.csv_bi')
        csv = edf.with_suffix('.csv')
        if csv_bi.exists() and csv.exists():
            valid.append((edf, csv_bi, csv))
        else:
            skipped += 1
    return valid, skipped

def load_recording(edf, csv_bi, csv):
    raw = mne.io.read_raw_edf(edf, preload=True)
    sfreq = raw.info['sfreq']
    signals = compute_bipolar_signals(raw)
    del raw
    full_signals, sfreq = resample_to_fs(signals, sfreq)
    return sfreq, full_signals, _load_binary_events(csv_bi), _load_multiclass_events(csv)

def iter_recordings(triplets, prefetch=2):
    ex = ThreadPoolExecutor(max_workers=2)
    futs = {}
    def sub(j):
        if j < len(triplets) and j not in futs: futs[j] = ex.submit(load_recording, *triplets[j])
    for j in range(prefetch): sub(j)
    try:
        for i, t in enumerate(triplets):
            for j in range(i + 1, i + 1 + prefetch): sub(j)
            try:
                data = futs.pop(i).result()
            except Exception as e:
                print(f"  skipping {t[0].name}: {type(e).__name__}: {e}")
                continue
            yield i, t, data
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

def window_starts(n_times, sfreq):
    max_time, starts, t = n_times / sfreq, [], 0.0
    while t + WINDOW_SIZE <= max_time:
        starts.append(t); t += WINDOW_SIZE
    return starts

def window_truth(starts, seizure_intervals, multiclass_events):
    y_bin, y_type = [], []
    for t in starts:
        is_seiz = any(_windows_overlap(t, t + WINDOW_SIZE, s, e) for s, e in seizure_intervals)
        lbls = _labels_overlapping_window(t, t + WINDOW_SIZE, multiclass_events) if is_seiz else set()
        y_bin.append(int(is_seiz)); y_type.append(next(iter(lbls)) if len(lbls) == 1 else None)
    return np.array(y_bin, dtype=int), y_type

def _segments(signals, sfreq, starts):
    return [signals[:, int(t * sfreq):int((t + WINDOW_SIZE) * sfreq)] for t in starts]

def _build_in_order(builder, segs, sfreq):
    out = [None] * len(segs)
    by_len = {}
    for k, s in enumerate(segs): by_len.setdefault(s.shape[1], []).append(k)
    for _, ks in by_len.items():
        for k, tns in zip(ks, builder(np.stack([segs[k] for k in ks]), sfreq)):
            out[k] = tns
    return np.stack(out).astype(np.float32)

@torch.no_grad()
def gate_probs_for(s1_model, signals, sfreq, starts):
    out = []
    for batch_starts in batched(starts, GPU_BATCH * 2):
        x = torch.from_numpy(_build_in_order(build_gate_tensors_batch, _segments(signals, sfreq, batch_starts), sfreq)).to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
            out.append(torch.sigmoid(s1_model(x).float()).cpu().numpy().reshape(-1))
    return np.concatenate(out) if out else np.zeros(0)

@torch.no_grad()
def stage2_probs_for(s2_model, signals, sfreq, starts, idxs, tta_hemi_swap=False):
    res = {}
    for chunk in batched(list(idxs), GPU_BATCH):
        x = torch.from_numpy(_build_in_order(build_stage2_tensors_batch, _segments(signals, sfreq, [starts[k] for k in chunk]), sfreq)).to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
            p = torch.softmax(s2_model(x)[0].float(), dim=1)
            if tta_hemi_swap:
                p = 0.5 * (p + torch.softmax(s2_model(hemisphere_swap(x))[0].float(), dim=1))
        res.update(zip(chunk, p.cpu().numpy()))
    return res

def _ensure_stage1_ckpt_exists():
    """Assemble stage1_gatekeeper.pth from best_weights + last checkpoint if only those were pushed."""
    if os.path.exists(STAGE1_CKPT):
        return
    best_p = os.path.join(CHECKPOINT_DIR, "stage1_gatekeeper_best_weights.pth")
    last_p = os.path.join(CHECKPOINT_DIR, "stage1_gatekeeper_last.pth")
    if not os.path.exists(best_p):
        raise FileNotFoundError(
            f"Neither {STAGE1_CKPT} nor {best_p} was found. Train the Stage 1 CNN first (python main.py train-cnn)."
        )
    sd = torch.load(best_p, map_location="cpu", weights_only=False)
    best_m = {}
    if os.path.exists(last_p):
        st = torch.load(last_p, map_location="cpu", weights_only=False)
        best_m = st.get("best_metrics", {})
    ck = {
        "classes": BINARY_CLASSES,
        "state_dict": sd,
        "model_cfg": STAGE1_CFG,
        "hyperparameters": {"dropout_rate": STAGE1_CFG["dropout"]},
        "best_dev": best_m,
        "recommended_gate_threshold": float(best_m.get("best_f1_threshold", GATE_THRESHOLD)),
    }
    torch.save(ck, STAGE1_CKPT)
    print(f"Assembled {STAGE1_CKPT} from {best_p}.")

def load_stage1_model():
    _ensure_stage1_ckpt_exists()
    ck = torch.load(STAGE1_CKPT, map_location=DEVICE, weights_only=False)
    m = build_gatekeeper(ck['model_cfg'], pretrained=False).to(DEVICE)
    m.load_state_dict(ck['state_dict']); m.eval()
    return m, ck

def load_stage2_model():
    if not os.path.exists(STAGE2_CKPT): return None, None
    ck = torch.load(STAGE2_CKPT, map_location=DEVICE, weights_only=False)
    m = build_mixvit(ck['num_classes'], ck['model_cfg'], pretrained=False).to(DEVICE)
    m.load_state_dict(ck['state_dict']); m.eval()
    return m, ck

def _weights_signature(state_dict):
    h = hashlib.sha1()
    for k, v in state_dict.items():
        if torch.is_tensor(v) and v.is_floating_point(): h.update(f"{k}:{float(v.double().sum()):.10e}".encode())
    return h.hexdigest()[:16]


def operating_point_path(objective):
    return os.path.join(RESULTS_DIR, f"gate_operating_point_{objective}.json")

def save_operating_point(objective, smooth_k, threshold, **extra):
    with open(operating_point_path(objective), "w") as f:
        json.dump(dict(objective=objective, gate_smooth_k=int(smooth_k), gate_threshold_full_dev=float(threshold), **extra),
                  f, indent=2)

def load_operating_point(objective):
    """Return the saved operating point dict for `objective` ("f1" / "f2"), or None if it was not calibrated yet."""
    p = operating_point_path(objective)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


mne.set_log_level('WARNING')

def collect_gate_outputs(root, s1_model):
    triplets, _ = find_triplets(root)
    if not triplets:
        raise RuntimeError(f"No valid (.edf, .csv_bi, .csv) triplets found in {root}.")
    print(f"Running the gate on {len(triplets)} full dev recordings in {root} for threshold calibration...")
    recs, t0 = [], time.time()
    for i, (edf, csv_bi, csv), (sfreq, signals, seiz, mc) in iter_recordings(triplets):
        starts = window_starts(signals.shape[1], sfreq)
        if not starts: continue
        y, _ = window_truth(starts, seiz, mc)
        recs.append(dict(stem=edf.stem, starts=np.asarray(starts), probs=gate_probs_for(s1_model, signals, sfreq, starts),
                         y=y, seiz=seiz, duration=signals.shape[1] / sfreq))
        if (i + 1) % 25 == 0 or i + 1 == len(triplets):
            print(f"  [{i + 1}/{len(triplets)}] {(time.time() - t0) / 60:.1f} min")
    return recs

def calibrate_gate(recs, cfg):
    y = np.concatenate([r['y'] for r in recs]).astype(bool)
    rows = []
    for k in cfg['smooth_options']:
        ps = np.concatenate([smooth_probs(r['probs'], k) for r in recs])
        auroc = roc_auc_score(y, ps) if 0 < y.sum() < len(y) else float('nan')
        auprc = average_precision_score(y, ps) if 0 < y.sum() < len(y) else float('nan')
        for th in cfg['thresholds']:
            m = binary_from_counts(**binary_counts(y, ps >= th))
            rows.append(dict(smooth_k=k, threshold=th, auroc=auroc, auprc=auprc, **m,
                             score=objective_score(m, cfg['objective'])))
    table = pd.DataFrame(rows)
    best = table.loc[table['score'].idxmax()].to_dict()
    k, th = int(best['smooth_k']), float(best['threshold'])
    ev = [event_counts(windows_to_events(smooth_probs(r['probs'], k) >= th, r['starts'], WINDOW_SIZE), r['seiz'], r['duration']) for r in recs]
    tot = {key: sum(e[key] for e in ev) for key in ('n_true', 'n_detected', 'n_fa', 'hours')}
    best.update(event_from_counts(**tot), n_true_events=tot['n_true'], hours=tot['hours'])
    return best, table

def ensure_gate_calibrated(force=False, objective=None):
    s1_model, ck = load_stage1_model()
    if 'gate_threshold_full_dev' in ck and not force:
        print(f"Gate already calibrated in {STAGE1_CKPT}: "
              f"gate_smooth_k={ck['gate_smooth_k']}, gate_threshold_full_dev={ck['gate_threshold_full_dev']:.2f}")
        return s1_model, ck
    if not os.path.exists(RAW_DEV_DIR):
        raise FileNotFoundError(f"RAW_DEV_DIR does not exist: {RAW_DEV_DIR}")
    sig = _weights_signature(ck['state_dict'])
    cache = os.path.join(RESULTS_DIR, "dev_full_gate_outputs.pkl")
    recs = None
    if os.path.exists(cache):
        c = pickle.load(open(cache, "rb"))
        if c.get('sig') == sig:
            recs = c['recs']; print(f"Using cached gate outputs for {len(recs)} dev recordings.")
    if recs is None:
        recs = collect_gate_outputs(RAW_DEV_DIR, s1_model)
        if recs: pickle.dump(dict(sig=sig, recs=recs), open(cache, "wb"))
    if recs:
        best, table = calibrate_gate(recs, GATE_CALIB_CFG if objective is None else dict(GATE_CALIB_CFG, objective=objective))
        table.to_csv(os.path.join(RESULTS_DIR, "gate_calibration_full_dev.csv"), index=False)
        ck['gate_threshold_full_dev'] = float(best['threshold'])
        ck['gate_smooth_k'] = int(best['smooth_k'])
        torch.save(ck, STAGE1_CKPT)
        total_win = sum(len(r['y']) for r in recs)
        seiz_win = int(sum(r['y'].sum() for r in recs))
        print("\n" + "=" * 64)
        print(f"Calibrated Gate on Full Dev ({len(recs)} recordings, {total_win} windows: "
              f"{total_win - seiz_win} bckg / {seiz_win} seiz)")
        print(f"  Best smoothing:  gate_smooth_k = {int(best['smooth_k'])} windows ({int(best['smooth_k']) * 2}s)")
        print(f"  Best threshold:  gate_threshold_full_dev = {best['threshold']:.2f}")
        print(f"  Window metrics:  F1={best['f1']:.4f} | Sens={best['sensitivity']:.4f} | "
              f"Spec={best['specificity']:.4f} | Prec={best['precision']:.4f}")
        print(f"  Curves:          AUROC={best['auroc']:.4f} | AUPRC={best['auprc']:.4f}")
        print(f"  Event metrics:   Event Sens={best['event_sensitivity']:.4f} ({int(best['n_detected'])}/{int(best['n_true_events'])}) | "
              f"FA/24h={best['fa_per_24h']:.2f} over {best['hours']:.2f}h")
        print("=" * 64)
        save_operating_point(objective or GATE_CALIB_CFG['objective'], int(best['smooth_k']), float(best['threshold']))
    return s1_model, ck
