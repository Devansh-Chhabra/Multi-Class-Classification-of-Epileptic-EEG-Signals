"""Clinical evaluation metrics (window level, event level, bootstrap CIs)."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import (accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score)


def calculate_evaluation_metrics(y_true, y_pred, y_prob, num_classes, verbose=True):
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    labels = list(range(num_classes))
    accuracy = accuracy_score(y_true, y_pred)
    sensitivity = recall_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    precision = precision_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    specificities = []
    for i in range(num_classes):
        tn = np.sum(cm) - np.sum(cm[i, :]) - np.sum(cm[:, i]) + cm[i, i]
        fp = np.sum(cm[:, i]) - cm[i, i]
        specificities.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
    specificity_macro = np.mean(specificities)

    y_true_bin = np.eye(num_classes)[y_true]
    auc_scores = []
    for i in range(num_classes):
        if 0 < np.sum(y_true_bin[:, i]) < len(y_true_bin):
            try:
                class_auc = roc_auc_score(y_true_bin[:, i], y_prob[:, i])
                if not np.isnan(class_auc): auc_scores.append(class_auc)
            except ValueError: continue
    auc = np.mean(auc_scores) if auc_scores else float('nan')

    if verbose:
        print("\n" + "=" * 40)
        print("--- Evaluation Metrics (Macro Averaged) ---")
        print(f"Accuracy:    {accuracy * 100:.2f}%")
        print(f"Sensitivity: {sensitivity * 100:.2f}% (Recall)")
        print(f"Specificity: {specificity_macro * 100:.2f}%")
        print(f"Precision:   {precision * 100:.2f}%")
        print(f"F1 Score:    {f1 * 100:.2f}%  (weighted F1: {f1_weighted * 100:.2f}%)")
        print(f"AUC:         {auc * 100:.2f}%")
        print("=" * 40 + "\n")

    return {'accuracy': accuracy, 'sensitivity': sensitivity, 'specificity': specificity_macro,
            'precision': precision, 'f1_score': f1, 'f1_weighted': f1_weighted, 'auc': auc}

def binary_counts(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    return dict(tp=int(np.sum(y & pred)), fp=int(np.sum(~y & pred)), fn=int(np.sum(y & ~pred)), tn=int(np.sum(~y & ~pred)))

def binary_from_counts(tp, fp, fn, tn, **_):
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    f2 = 5 * prec * sens / (4 * prec + sens) if (4 * prec + sens) else 0.0
    return dict(sensitivity=sens, specificity=spec, precision=prec, f1=f1, f2=f2,
                balanced_acc=(sens + spec) / 2, accuracy=(tp + tn) / max(1, tp + fp + fn + tn))

def binary_metrics(y, prob, threshold):
    out = binary_from_counts(**binary_counts(y, np.asarray(prob) >= threshold))
    y = np.asarray(y, int)
    both = 0 < y.sum() < len(y)
    out['auroc'] = roc_auc_score(y, prob) if both else float('nan')
    out['auprc'] = average_precision_score(y, prob) if both else float('nan')
    out['threshold'] = float(threshold)
    return out

def objective_score(m, objective):
    if objective.startswith("sens>="):
        target = float(objective.split(">=")[1])
        return m['specificity'] if m['sensitivity'] >= target else -1.0 + m['sensitivity']
    return m[objective]

def best_threshold(y, prob, thresholds, objective="f1"):
    y = np.asarray(y, bool); prob = np.asarray(prob)
    best = None
    for th in thresholds:
        m = binary_from_counts(**binary_counts(y, prob >= th)); m['threshold'] = float(th)
        if best is None or objective_score(m, objective) > objective_score(best, objective):
            best = m
    return best

def smooth_probs(prob, k):
    prob = np.asarray(prob, dtype=np.float64)
    if k <= 1 or len(prob) == 0: return prob
    return uniform_filter1d(prob, size=int(k), mode='nearest')

def windows_to_events(pred, starts, window_sec):
    events, cur = [], None
    for p, t in zip(pred, starts):
        if p:
            if cur is not None and t <= cur[1] + 1e-6: cur[1] = t + window_sec
            else:
                if cur is not None: events.append(tuple(cur))
                cur = [t, t + window_sec]
        elif cur is not None:
            events.append(tuple(cur)); cur = None
    if cur is not None: events.append(tuple(cur))
    return events

def merge_intervals(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return [tuple(x) for x in out]

def event_counts(pred_events, true_events, duration_sec):
    ov = lambda a, b: max(a[0], b[0]) < min(a[1], b[1])
    true_events = merge_intervals(true_events)
    detected = sum(any(ov(t, p) for p in pred_events) for t in true_events)
    false_alarms = sum(not any(ov(p, t) for t in true_events) for p in pred_events)
    return dict(n_true=len(true_events), n_detected=detected, n_fa=false_alarms, hours=duration_sec / 3600.0)

def event_from_counts(n_true, n_detected, n_fa, hours, **_):
    return dict(event_sensitivity=n_detected / n_true if n_true else float('nan'),
                fa_per_24h=n_fa / hours * 24 if hours > 0 else float('nan'))

def bootstrap_ci(n_units, stat_fn, n_boot=1000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    samples = [stat_fn(rng.integers(0, n_units, n_units)) for _ in range(n_boot)]
    out = {}
    for k in samples[0]:
        v = np.array([s[k] for s in samples], dtype=float)
        v = v[~np.isnan(v)]
        out[k] = (float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2)))) if len(v) else (float('nan'),) * 2
    return out

def fmt_ci(value, ci, pct=True):
    s = 100 if pct else 1
    return f"{value * s:.2f} [{ci[0] * s:.2f}, {ci[1] * s:.2f}]"
