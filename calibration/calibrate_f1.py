"""Step 4A (F1) - calibrate the gate (smoothing window + threshold) on the full dev recordings with the F1 objective.

    python -m calibration.calibrate_f1 [--force]
"""
from calibration.gate_calibration_core import ensure_gate_calibrated


def main(force=False):
    return ensure_gate_calibrated(force=force, objective="f1")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="F1-based gate calibration on dev")
    ap.add_argument("--force", action="store_true", help="recompute even if a calibration already exists")
    main(ap.parse_args().force)
