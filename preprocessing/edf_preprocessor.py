"""Step 1 - dataset preparation: raw TUSZ EDF recordings -> Stage 1 / Stage 2 `.npy` image tensors.

    python -m preprocessing.edf_preprocessor --splits train dev eval"""
import os
import mne
import numpy as np
import pandas as pd
import random
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from scipy.signal import resample_poly
from config import (DEVICE,
    FS,
    GPU_BATCH,
    MAX_BCKG_CHUNKS_PER_FILE,
    PERI_ICTAL_ADJACENCY_SEC,
    RAW_DEV_DIR,
    RAW_EVAL_DIR,
    RAW_TRAIN_DIR,
    REQUIRED_ELECTRODES,
    SEIZURE_CLASSES,
    STAGE1_DEV_DIR,
    STAGE1_EVAL_DIR,
    STAGE1_TRAIN_DIR,
    STAGE2_DEV_DIR,
    STAGE2_EVAL_DIR,
    STAGE2_TRAIN_DIR,
    UNIVERSAL_BIPOLAR_PAIRS,
    WINDOW_SIZE)
from preprocessing.tensor_builders import batched, build_gate_tensors_batch, build_stage2_tensors_batch


mne.set_log_level('WARNING')
BINARY_SEIZURE_LABELS = {"seiz"}

def compute_bipolar_signals(raw_edf):
    available_channels = raw_edf.ch_names
    channel_mapping = {}
    for ch in available_channels:
        clean_name = ch.replace('EEG ', '').split('-')[0].upper()
        if clean_name in REQUIRED_ELECTRODES:
            channel_mapping[clean_name] = ch
    if len(channel_mapping) < len(REQUIRED_ELECTRODES): raise ValueError("Missing required electrodes in EDF.")

    raw_data = raw_edf.get_data()
    bipolar_matrix = []
    for pair in UNIVERSAL_BIPOLAR_PAIRS:
        anode_idx = available_channels.index(channel_mapping[pair[0]])
        cathode_idx = available_channels.index(channel_mapping[pair[1]])
        bipolar_matrix.append(raw_data[anode_idx] - raw_data[cathode_idx])
    return np.array(bipolar_matrix)

def _load_binary_events(csv_bi_path):
    df = pd.read_csv(csv_bi_path, comment='#')
    df.columns = df.columns.str.strip()
    df['label'] = df['label'].astype(str).str.strip().str.lower()
    seiz_rows = df[df['label'].isin(BINARY_SEIZURE_LABELS)]
    return list(zip(seiz_rows['start_time'].round(2), seiz_rows['stop_time'].round(2)))

def _load_multiclass_events(csv_path):
    df = pd.read_csv(csv_path, comment='#')
    df.columns = df.columns.str.strip()
    df['label'] = df['label'].astype(str).str.strip().str.lower()
    df = df[df['label'].isin(SEIZURE_CLASSES)]
    if df.empty: return []
    df['start_time'] = df['start_time'].round(2)
    df['stop_time'] = df['stop_time'].round(2)
    grouped = df.groupby(['start_time', 'stop_time', 'label']).size().reset_index(name='n_channels')
    return list(zip(grouped['start_time'], grouped['stop_time'], grouped['label']))

def _windows_overlap(w_start, w_stop, e_start, e_stop): return max(w_start, e_start) < min(w_stop, e_stop)

def build_stage1_chunks(max_time, seizure_intervals):
    seiz_chunks, bckg_chunks = [], []
    t = 0.0
    while t + WINDOW_SIZE <= max_time:
        is_seiz = any(_windows_overlap(t, t + WINDOW_SIZE, s, e) for s, e in seizure_intervals)
        (seiz_chunks if is_seiz else bckg_chunks).append((t, t + WINDOW_SIZE))
        t += WINDOW_SIZE

    priority_bckg, standard_bckg = [], []
    for c_start, c_stop in bckg_chunks:
        is_peri_ictal = any(abs(c_stop - s) <= PERI_ICTAL_ADJACENCY_SEC or abs(c_start - e) <= PERI_ICTAL_ADJACENCY_SEC for s, e in seizure_intervals)
        (priority_bckg if is_peri_ictal else standard_bckg).append((c_start, c_stop))

    final_bckg = priority_bckg[:MAX_BCKG_CHUNKS_PER_FILE]
    remaining = MAX_BCKG_CHUNKS_PER_FILE - len(final_bckg)
    if remaining > 0 and standard_bckg:
        final_bckg += random.sample(standard_bckg, min(remaining, len(standard_bckg)))
    return seiz_chunks, final_bckg

def _labels_overlapping_window(w_start, w_stop, multiclass_events):
    return set(label for (s, e, label) in multiclass_events if _windows_overlap(w_start, w_stop, s, e))

def build_stage2_chunks(seiz_chunks, multiclass_events):
    clean_chunks = []
    n_dropped = 0
    for chunk_idx, (w_start, w_stop) in enumerate(seiz_chunks):
        labels = _labels_overlapping_window(w_start, w_stop, multiclass_events)
        if len(labels) == 1: clean_chunks.append((w_start, w_stop, next(iter(labels)), chunk_idx))
        else: n_dropped += 1
    return clean_chunks, n_dropped

_SAVE_POOL = ThreadPoolExecutor(max_workers=8)

def _build_and_save(jobs, builder, sfreq):
    by_len = {}
    for seg, path in jobs:
        by_len.setdefault(seg.shape[1], []).append((seg, path))
    pending = []
    for _, group in by_len.items():
        for batch in batched(group, GPU_BATCH):
            tensors = builder(np.stack([seg for seg, _ in batch]), sfreq)
            for tensor, (_, path) in zip(tensors, batch):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                pending.append(_SAVE_POOL.submit(np.save, path, tensor))
    for f in pending: f.result()
    return len(pending)

def resample_to_fs(sig, sfreq, target=FS):
    sfreq = float(sfreq)
    if abs(sfreq - target) < 1e-6:
        return sig, float(target)
    fr = Fraction(int(target), int(round(sfreq)))   # 1000->1/4, 500->1/2, 256->125/128 ...
    out = np.stack([resample_poly(ch, fr.numerator, fr.denominator) for ch in sig])
    return out, float(target)

def _load_file(edf_path, csv_bi_path, csv_path):
    raw = mne.io.read_raw_edf(edf_path, preload=True)
    sfreq = raw.info['sfreq']
    full_signals = compute_bipolar_signals(raw)
    del raw
    full_signals, sfreq = resample_to_fs(full_signals, sfreq)     # every recording is brought to FS (250 Hz) before windowing
    seizure_intervals = _load_binary_events(csv_bi_path)
    multiclass_events = _load_multiclass_events(csv_path)
    return sfreq, full_signals, seizure_intervals, multiclass_events

def process_single_file(edf_path, csv_bi_path, csv_path, stage1_out_dir, stage2_out_dir, loaded=None):
    try:
        sfreq, full_signals, seizure_intervals, multiclass_events = (loaded.result() if loaded is not None else _load_file(edf_path, csv_bi_path, csv_path))
        max_time = full_signals.shape[1] / sfreq
        patient_session_id = edf_path.stem

        seiz_chunks, bckg_chunks = build_stage1_chunks(max_time, seizure_intervals)
        jobs = []
        for idx, (w_start, w_stop) in enumerate(seiz_chunks + bckg_chunks):
            label_dir = "1_seiz" if idx < len(seiz_chunks) else "0_bckg"
            s_idx, e_idx = int(w_start * sfreq), int(w_stop * sfreq)
            segment = full_signals[:, s_idx:e_idx]
            if segment.shape[1] < int(WINDOW_SIZE * sfreq) * 0.9: continue
            jobs.append((segment, os.path.join(stage1_out_dir, label_dir, f"{patient_session_id}_s1_{idx}.npy")))
        n_stage1 = _build_and_save(jobs, build_gate_tensors_batch, sfreq)

        stage2_chunks, n_dropped = build_stage2_chunks(seiz_chunks, multiclass_events)
        jobs = []
        for w_start, w_stop, label, chunk_idx in stage2_chunks:
            s_idx, e_idx = int(w_start * sfreq), int(w_stop * sfreq)
            segment = full_signals[:, s_idx:e_idx]
            if segment.shape[1] < int(WINDOW_SIZE * sfreq) * 0.9: continue
            jobs.append((segment, os.path.join(stage2_out_dir, label, f"{patient_session_id}_s2_chk{chunk_idx}.npy")))
        n_stage2 = _build_and_save(jobs, build_stage2_tensors_batch, sfreq)

        return f"Processed {patient_session_id}: Stage1={n_stage1}, Stage2={n_stage2} (Dropped {n_dropped} conflicting)"
    except Exception as e:
        return f"Error {edf_path.name}: {str(e)}"

def run_pipeline(dataset_root, stage1_out_dir, stage2_out_dir):
    base_path = Path(dataset_root)
    valid_triplets = [
        (edf, edf.with_suffix('.csv_bi'), edf.with_suffix('.csv'))
        for edf in base_path.rglob('*.edf')
        if edf.with_suffix('.csv_bi').exists() and edf.with_suffix('.csv').exists()
    ]
    print(f"Found {len(valid_triplets)} valid EDF/csv_bi/csv triplets in {dataset_root}.")
    if not valid_triplets: return

    loader = ThreadPoolExecutor(max_workers=2)
    futures = {}
    def _prefetch(j):
        if j < len(valid_triplets) and j not in futures: futures[j] = loader.submit(_load_file, *valid_triplets[j])
    _prefetch(0); _prefetch(1)

    for i, (edf, csv_bi, csv) in enumerate(valid_triplets, 1):
        _prefetch(i)
        res = process_single_file(edf, csv_bi, csv, stage1_out_dir, stage2_out_dir, loaded=futures.pop(i - 1))
        if i % 10 == 0 or i == len(valid_triplets) or res.startswith("Error"):
            print(f"[{i}/{len(valid_triplets)}] {res}")
    loader.shutdown()

SPLITS = {
    "train": (RAW_TRAIN_DIR, STAGE1_TRAIN_DIR, STAGE2_TRAIN_DIR),
    "dev": (RAW_DEV_DIR, STAGE1_DEV_DIR, STAGE2_DEV_DIR),
    "eval": (RAW_EVAL_DIR, STAGE1_EVAL_DIR, STAGE2_EVAL_DIR),
}

def build_datasets(splits=("train", "dev")):
    """Run the tensor-building pipeline for the requested splits ("train", "dev" and/or "eval")."""
    print(f"Building tensors on: {DEVICE}")
    for split in splits:
        input_root, s1_dir, s2_dir = SPLITS[split]
        if os.path.exists(input_root):
            print(f"\n{'='*50}\nProcessing: {input_root}\n{'='*50}")
            os.makedirs(s1_dir, exist_ok=True); os.makedirs(s2_dir, exist_ok=True)
            run_pipeline(input_root, s1_dir, s2_dir)
        else: print(f"Directory not found: {input_root}. Please check the raw data path (see config.py).")
    print("\nDataset generation complete!")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Raw TUSZ EDF -> Stage 1 / Stage 2 .npy tensors")
    ap.add_argument("--splits", nargs="+", default=["train", "dev"], choices=["train", "dev", "eval"])
    build_datasets(ap.parse_args().splits)
