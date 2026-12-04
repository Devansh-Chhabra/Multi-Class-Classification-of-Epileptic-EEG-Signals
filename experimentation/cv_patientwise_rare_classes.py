"""Final patient-wise 5-fold CV, v2 folds: patients of all three rare classes (spsz, mysz, tnsz) are always trained on, never validated.

20 epochs / patience 15 per fold; results are saved as `<model>_v2` (e.g. cv_mixvit_full_nocls_v2_f0_best_weights.pth).

    python -m experimentation.cv_patientwise_rare_classes [--models mixvit_full_nocls] [--rescore-v1]
"""
from experimentation.cv_core import run_cv_preset, score_models, rescore_v1_on_v2


def main(models=("mixvit_full_nocls",), fold_ids=None, rescore_v1=False):
    run_cv_preset("v2", list(models), fold_ids)
    score_models("v2", list(models))
    if rescore_v1:
        rescore_v1_on_v2()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Patient-wise 5-fold CV, spsz + mysz + tnsz patients forced into training")
    ap.add_argument("--models", nargs="+", default=["mixvit_full_nocls"])
    ap.add_argument("--fold-ids", nargs="+", type=int, default=None, help="folds to run (default: all 5)")
    ap.add_argument("--rescore-v1", action="store_true", help="also re-score the v1 results on the v2 validation patients")
    a = ap.parse_args()
    main(a.models, a.fold_ids, a.rescore_v1)
