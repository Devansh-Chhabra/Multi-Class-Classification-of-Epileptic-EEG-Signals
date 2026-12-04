"""Final patient-wise 5-fold CV, v1 folds: patients with myoclonic (mysz) windows are always trained on, never validated.

20 epochs / patience 15 per fold; checkpoints and out-of-fold predictions are named `cv_<model>_f<fold>` / `oof_<model>_f<fold>`.

    python -m experimentation.cv_patientwise_mysz [--models mixvit_full_nocls] [--fold-ids 0 1 2 3 4]
"""
from experimentation.cv_core import run_cv_preset, score_models


def main(models=("mixvit_full_nocls",), fold_ids=None):
    run_cv_preset("v1", list(models), fold_ids)
    score_models("v1", list(models))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Patient-wise 5-fold CV, myoclonic patients forced into training")
    ap.add_argument("--models", nargs="+", default=["mixvit_full_nocls"])
    ap.add_argument("--fold-ids", nargs="+", type=int, default=None, help="folds to run (default: all 5)")
    a = ap.parse_args()
    main(a.models, a.fold_ids)
