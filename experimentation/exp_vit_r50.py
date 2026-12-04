"""Model-selection experiment: plain hybrid R50+ViT-B/16 baseline on the same folds; 5-fold, 3 epochs, v1 folds.

    python -m experimentation.exp_vit_r50 [--fold-ids 0 1 2 3 4]
"""
from experimentation.cv_core import run_cv_preset, score_models

MODELS = ['vit_r50_b16']


def main(fold_ids=None):
    run_cv_preset("experiment", MODELS, fold_ids)
    score_models("experiment", MODELS)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fold-ids", nargs="+", type=int, default=None, help="folds to run (default: all 5)")
    main(ap.parse_args().fold_ids)
