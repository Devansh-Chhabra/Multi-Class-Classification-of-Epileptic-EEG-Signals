"""Safety check: the eval split must share no patient (and no recording) with train or dev."""
import os
from config import PROCESSED_ROOT, RAW_DEV_DIR, RAW_EVAL_DIR, RAW_TRAIN_DIR, RESULTS_DIR


SPLIT_NAMES = ("train", "dev", "eval")

def _ids_from_tree(root, exts):
    patients, recordings = set(), set()
    if not os.path.isdir(root):
        return patients, recordings
    for dp, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(exts):
                parts = os.path.splitext(f)[0].split("_")
                patients.add(parts[0])
                recordings.add("_".join(parts[:3]))
    return patients, recordings

def collect_split_ids():
    ids = {}
    raw = {"train": RAW_TRAIN_DIR, "dev": RAW_DEV_DIR, "eval": RAW_EVAL_DIR}
    for s in SPLIT_NAMES:
        p1, r1 = _ids_from_tree(os.path.join(PROCESSED_ROOT, s), (".npy",))
        p2, r2 = _ids_from_tree(raw[s], (".edf",))
        ids[s] = dict(patients=p1 | p2, recordings=r1 | r2)
    return ids

def assert_no_leakage(verbose=True):
    """Raise RuntimeError if any patient or recording appears in more than one of train / dev / eval."""
    ids = collect_split_ids()
    if verbose:
        for s in SPLIT_NAMES:
            print(f"[leakage check] {s:5s}: {len(ids[s]['patients']):4d} patients, {len(ids[s]['recordings']):5d} recordings")
    if not ids["eval"]["patients"]:
        raise RuntimeError("No eval tensors / recordings found: nothing to check (see config.py for the expected layout).")
    problems = []
    for i, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[i + 1:]:
            for kind in ("patients", "recordings"):
                both = ids[a][kind] & ids[b][kind]
                if both:
                    problems.append(f"{len(both)} {kind} shared between '{a}' and '{b}', e.g. {sorted(both)[:5]}")
    # Stage 1 eval predictions (if already produced) must refer to eval recordings only
    csv = os.path.join(RESULTS_DIR, "eval_stage1_window_predictions.csv")
    if os.path.exists(csv):
        import pandas as pd
        df = pd.read_csv(csv, usecols=lambda c: c in ("stem", "rec"))
        if "stem" in df.columns:
            stems = set(df["stem"].astype(str))
            bad = {s for s in stems if s.split("_")[0] in (ids["train"]["patients"] | ids["dev"]["patients"])}
            if bad:
                problems.append(f"{len(bad)} recordings in eval_stage1_window_predictions.csv belong to train/dev patients")
    if problems:
        raise RuntimeError("DATA LEAKAGE between splits:\n  " + "\n  ".join(problems))
    if verbose:
        print("[leakage check] OK: train / dev / eval are patient- and recording-disjoint.")
    return True
