"""Calibration: fit temperature + thresholds on VAL, and use a calibration (no CLI needed for use).

  FIT (needs the data splits; run once per trained model, writes <run>/calibration.json)
    python calibration.py --run swin_only_s42
    python detect.py calibrate --run swin_only_s42        # same thing, through detect.py

  USE (library): load_calibration(), get_calibration(), calibrated_p_ai(), verdict_from_margin(),
                 confidence(), trust_notes(), ... (imported by detect.py)

Needs train.py in the same folder (shared settings, model and dataset code).
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize, minimize_scalar
from torch.utils.data import DataLoader

from train import (AI_IDX, RUN, SPLITS_DIR, TEST_SPLIT, ImageCsvDataset, drop_unreadable,
                   find_test_split, inference_context, load_model, model_device, resolve_run, run_dir)

# --- calibration / verdict settings ---
SURE_P = 0.95              # "Very sure" threshold
N_ECE_BINS = 15            # bins for the reliability diagram / ECE
N_REL_BINS = 10            # equal-count score bins stored for the "N similar pictures" statement
FALLBACK_CAL = {"T": 1.0, "z_lo": -1.0, "z_hi": 1.0}   # used if calibration.json is missing


# ============================================================================
# Using a calibration: loading, probabilities, verdicts, reliability notes
# ============================================================================
def load_calibration(run=RUN):
    with open(f"{run_dir(run)}/calibration.json") as fh:
        rep = json.load(fh)
    lo, hi = rep["uncertain_band_z"]
    T, b = rep["temperature"], rep.get("bias", 0.0)
    trust = rep.get("trust", {})
    if lo > hi:  # file written by the old code: repair the band; its trust figures are invalid
        lo, hi = order_thresholds(lo, hi, -b * T)
        trust = {}
        print("Note: calibration.json has reversed thresholds. Please run calibration again.")
    return {"T": T, "b": b, "z_lo": lo, "z_hi": hi,
            "val_prior": rep.get("val_prior", 0.5), "bins": rep.get("reliability_bins", []),
            "trust": trust,
            "ece_test": rep.get("ece_test_unseen_calibrated"), "ece_val": rep.get("ece_val_calibrated")}


def get_calibration(run):
    try:
        return load_calibration(run), True
    except FileNotFoundError:
        return dict(FALLBACK_CAL), False


def calibrated_p_ai(z, cal):
    """P(AI) = sigmoid(z / T + b), optionally shifted to a user-given prior (cal['prior'])."""
    logit = z / cal["T"] + cal.get("b", 0.0)
    prior = cal.get("prior")
    if prior is not None:
        vp = min(0.999, max(0.001, cal.get("val_prior", 0.5)))
        prior = min(0.999, max(0.001, prior))
        logit += np.log(prior / (1 - prior)) - np.log(vp / (1 - vp))
    return float(1 / (1 + np.exp(-np.clip(logit, -60, 60))))


def neutral_z(cal):
    """Raw score at which the calibrated P(AI) is 50% (0 unless a bias term was fitted)."""
    return -cal.get("b", 0.0) * cal["T"]


def order_thresholds(a, b, neutral=0.0):
    """Return (lo, hi) with lo <= neutral <= hi.

    With a well-separating model the 1st percentile of AI scores can lie ABOVE the 99th percentile of
    real scores. Ordering them keeps an 'uncertain' band and stops verdict and percentage disagreeing.
    """
    return min(a, b, neutral), max(a, b, neutral)


def disagrees(p_ai, verdict):
    """True if the percentage (e.g. after --prior) points the other way from the evidence verdict."""
    return (verdict == "likely AI-generated" and p_ai < 0.5) or (verdict == "likely real" and p_ai > 0.5)


def verdict_from_margin(z, cal):
    return "likely AI-generated" if z >= cal["z_hi"] else "likely real" if z <= cal["z_lo"] else "uncertain"


def confidence(p_ai, verdict):
    if verdict == "uncertain" or disagrees(p_ai, verdict):
        return "LOW"
    return "HIGH" if max(p_ai, 1 - p_ai) >= SURE_P else "MEDIUM"


def empirical_bin(z, bins):
    """(bin, outside) for the validation score bin this z falls in; None if no bins are stored."""
    if not bins:
        return None, False
    outside = z < bins[0]["lo"] or z > bins[-1]["hi"]
    for b in bins:
        if z < b["hi"]:
            return b, outside
    return bins[-1], outside


def trust_notes(cal):
    """(technical, plain) reliability notes computed from the unseen-generator TEST numbers."""
    t = cal.get("trust") or {}
    pa, pr = t.get("ai_call_precision_test"), t.get("real_call_precision_test")
    if pa is None or pr is None:
        msg = "No measured reliability figures are available yet (run: python src/detect.py calibrate)."
        return msg, msg

    def one_in(p):
        return "almost never" if p >= 0.999 else f"roughly 1 time in {max(2, round(1 / (1 - p)))}"

    unseen = t.get("test_split", "test_unseen") == "test_unseen"
    where = "On AI generators the model had never seen" if unseen else "On a held-out test set"
    measured = "on generators I had never seen" if unseen else "on a held-out test set"
    tech = (f"{where}, an 'AI' verdict was right {pa:.1%} of the time and "
            f"a 'real' verdict was right {pr:.1%} of the time (uncertain answers excluded). "
            "Pictures very different from the 200x200 test images may be less reliable.")
    plain = (f"When I say a picture is AI-made I am wrong {one_in(pa)}; when I say it is real I am wrong "
             f"{one_in(pr)} (measured {measured}).")
    if cal.get("ece_test") is not None:
        plain += (f" On that test set my percentages were off by about {cal['ece_test'] * 100:.0f} "
                  "points on average.")
    return tech, plain

# ============================================================================
# Evaluation and calibration maths
# ============================================================================
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def fit_temperature(z, y):
    s = np.where(y == 1, 1.0, -1.0)
    nll = lambda logT: float(np.mean(np.logaddexp(0, -s * z / np.exp(logT))))  # noqa: E731
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def fit_temperature_bias(z, y):
    """Platt scaling, P(AI) = sigmoid(z / T + b). Needed when the loss was class-weighted."""
    s = np.where(y == 1, 1.0, -1.0)

    def nll(v):
        return float(np.mean(np.logaddexp(0, -s * (z * np.exp(-v[0]) + v[1]))))

    res = minimize(nll, x0=[0.0, 0.0], method="L-BFGS-B", bounds=[(-3, 3), (-20, 20)])
    return float(np.exp(res.x[0])), float(res.x[1])


def ece(p, y, n_bins=N_ECE_BINS):
    """Binary ECE on P(AI): weighted |fraction of AI - mean predicted P(AI)| per bin."""
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total, curve = 0.0, []
    for b in range(n_bins):
        m = bins == b
        if m.sum() == 0:
            continue
        total += m.mean() * abs(y[m].mean() - p[m].mean())
        curve.append((p[m].mean(), y[m].mean(), int(m.sum())))
    return float(total), curve


def rates(z, y, thr):
    pred = z >= thr
    return {"tpr": float(pred[y == 1].mean()), "fpr": float(pred[y == 0].mean()),
            "acc": float((pred == (y == 1)).mean())}


def reliability_bins(z, y, n_bins=N_REL_BINS):
    """Equal-count score bins with the observed fraction of AI (the data behind 'K of N were AI')."""
    edges = np.unique(np.quantile(z, np.linspace(0, 1, n_bins + 1)))
    out = []
    for i in range(len(edges) - 1):
        last = i == len(edges) - 2
        m = (z >= edges[i]) & ((z <= edges[i + 1]) if last else (z < edges[i + 1]))
        if m.sum():
            out.append({"lo": float(edges[i]), "hi": float(edges[i + 1]), "n": int(m.sum()),
                        "frac_ai": float(y[m].mean())})
    return out

# ============================================================================
# Scoring a split CSV
# ============================================================================
def csv_margins(model, df):
    """Margins z for every row of a split CSV, using the training dataset class."""
    meta = model.meta
    device = model_device(model)
    ds = ImageCsvDataset(df, False, meta["use_freq"], meta["freq_input"])
    batch_size = 64 if torch.device(device).type == "cuda" else 4
    loader = DataLoader(ds, batch_size=batch_size, num_workers=8, pin_memory=torch.device(device).type == "cuda")
    out = []
    with torch.no_grad():
        for x, f, _ in loader:
            with inference_context(device):
                logits = model(x.to(device, non_blocking=True), f.to(device, non_blocking=True)).float()
            out.append((logits[:, AI_IDX] - logits[:, 1 - AI_IDX]).cpu().numpy())
    return np.concatenate(out)

# ============================================================================
# Fitting a calibration on VAL (and reporting transfer to TEST)
# ============================================================================
def calibration_inputs(out_dir, splits_dir=None, test_split=None):
    """(splits_dir, test_name, class_weighted): explicit flags first, then what training recorded."""
    info = {}
    if os.path.exists(f"{out_dir}/run_info.json"):
        with open(f"{out_dir}/run_info.json") as fh:
            info = json.load(fh)
    else:
        print("Note: no run_info.json for this run. Check the splits folder below, and pass --splits_dir "
              "if needed. A class-weighted run cannot be detected without it.")
    chosen = os.path.expanduser(splits_dir or info.get("splits_dir") or SPLITS_DIR)
    if test_split is None:
        # a different folder than in training: the recorded split name no longer applies
        test_split = (info.get("test_split") or TEST_SPLIT) if splits_dir is None else TEST_SPLIT
    test_name = None if test_split == "none" else find_test_split(chosen, test_split)
    return chosen, test_name, bool(info.get("args", {}).get("class_weight", False))


def calibrate_main(argv, prog="detect.py calibrate"):
    ap = argparse.ArgumentParser(prog=prog,
                                 description="Fit temperature + thresholds on VAL, report transfer on TEST (unseen generators).")
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--splits_dir", default=None,
                    help="folder with val.csv (default: the folder recorded in the run's run_info.json)")
    ap.add_argument("--test_split", choices=["auto", "test_unseen", "test_seen", "none"], default=None,
                    help="default: the split recorded in run_info.json, else auto")
    ap.add_argument("--num_workers", type=int, default=8)
    a = ap.parse_args(argv)
    a.run = resolve_run(a.run, strict=True)
    out_dir = run_dir(a.run)
    splits_dir, test_name, class_weighted = calibration_inputs(out_dir, a.splits_dir, a.test_split)
    print(f"splits: {splits_dir} | test set: {test_name or 'none'}")

    model = load_model(a.run)
    val = drop_unreadable(pd.read_csv(f"{splits_dir}/val.csv"), "val", a.num_workers)
    zv, yv = csv_margins(model, val), val.label.values
    sets = [("val", zv, yv)]
    test = zt = yt = None
    if test_name:
        test = drop_unreadable(pd.read_csv(f"{splits_dir}/{test_name}.csv"), test_name, a.num_workers)
        zt, yt = csv_margins(model, test), test.label.values
        sets.append((test_name, zt, yt))

    # --- temperature scaling (fit on val only) ---
    if class_weighted:
        Tm, bias = fit_temperature_bias(zv, yv)
        print(f"Class-weighted run: Temperature T = {Tm:.3f}, bias b = {bias:+.3f}")
    else:
        Tm, bias = fit_temperature(zv, yv), 0.0
        print(f"Temperature T = {Tm:.3f}   (T > 1 means the raw model was over-confident)")
    neutral = neutral_z({"T": Tm, "b": bias})
    report = {"run": a.run, "temperature": Tm, "bias": bias, "val_prior": float(yv.mean()),
              "splits_dir": splits_dir, "test_split": test_name}
    curves = {}
    for name, z, y in sets:
        e_raw, c_raw = ece(sigmoid(z), y)
        e_cal, c_cal = ece(sigmoid(z / Tm + bias), y)
        key = "val" if name == "val" else "test_unseen"  # key name kept for compatibility
        report[f"ece_{key}_raw"], report[f"ece_{key}_calibrated"] = e_raw, e_cal
        curves[name] = (c_raw, c_cal)
        print(f"ECE {name:12s} raw {e_raw:.4f} -> calibrated {e_cal:.4f}")

    # --- thresholds, chosen on val only (margin space; T does not change them) ---
    z_real, z_ai = zv[yv == 0], zv[yv == 1]
    thr = {"z_hi_1pct_fpr": float(np.quantile(z_real, 0.99)),
           "z_hi_5pct_fpr": float(np.quantile(z_real, 0.95)),
           "z_lo_99pct_tpr": float(np.quantile(z_ai, 0.01))}
    cand = np.unique(np.quantile(zv, np.linspace(0.01, 0.99, 197)))
    youden = [(lambda r: r["tpr"] - r["fpr"])(rates(zv, yv, t)) for t in cand]
    thr["z_youden"] = float(cand[int(np.argmax(youden))])
    thr["z_default_0"] = 0.0
    report["thresholds"] = thr

    print("\n=== Thresholds chosen on VAL (TPR / FPR / accuracy per set) ===")
    report["rates"] = {}
    for k, t in thr.items():
        if k == "z_lo_99pct_tpr":
            continue
        report["rates"][k] = {name: rates(z, y, t) for name, z, y in sets}
        print(f"{k:16s} {t:7.2f} | " + " | ".join(
            f"{name}: {r['tpr']:.3f} / {r['fpr']:.3f} / {r['acc']:.3f}" for name, r in report["rates"][k].items()))

    # --- three-way verdict: real / uncertain / AI (+ the measured trust numbers detect.py quotes) ---
    lo, hi = order_thresholds(thr["z_lo_99pct_tpr"], thr["z_hi_1pct_fpr"], neutral)
    print(f"\n=== Three-way verdict: real if z <= {lo:.2f}, AI if z >= {hi:.2f}, else uncertain ===")
    trust = {"test_split": test_name}
    for name, z, y in sets:
        ai_call, real_call = z >= hi, z <= lo
        unc = ~(ai_call | real_call)
        p_ai_prec = float(y[ai_call].mean()) if ai_call.any() else float("nan")
        p_real_prec = float((1 - y[real_call]).mean()) if real_call.any() else float("nan")
        key = "val" if name == "val" else "test"
        trust[f"ai_call_precision_{key}"], trust[f"real_call_precision_{key}"] = p_ai_prec, p_real_prec
        trust[f"uncertain_fraction_{key}"] = float(unc.mean())
        print(f"{name:12s} AI-calls {ai_call.mean():.1%} (precision {p_ai_prec:.3f}) | "
              f"real-calls {real_call.mean():.1%} (real fraction {p_real_prec:.3f}) | uncertain {unc.mean():.1%}")
    report["trust"] = {k: (None if v != v else v) for k, v in trust.items()}   # NaN -> null
    report["uncertain_band_z"] = [lo, hi]

    # --- real-percentage evidence: observed AI fraction per equal-count VAL score bin ---
    report["reliability_bins"] = reliability_bins(zv, yv)
    print("\n=== Observed AI fraction per VAL score bin (what detect.py quotes as 'K of N were AI') ===")
    for b in report["reliability_bins"]:
        print(f"  z in [{b['lo']:+7.2f}, {b['hi']:+7.2f}]  n={b['n']:5d}  AI fraction {b['frac_ai']:.3f}")

    if test is not None and "generator" in test.columns:
        # --- per-generator TPR on test at the 1%-FPR threshold ---
        print(f"\n=== Test TPR per generator at z >= {hi:.2f} (val-chosen, 1% FPR) ===")
        report["test_tpr_per_generator"] = {}
        for g in test[test.label == 1].generator.unique():
            m = (test.generator == g).values
            v = float((zt[m] >= hi).mean())
            report["test_tpr_per_generator"][g] = v
            print(f"  {g:18s} {v:.3f}")

    if test is not None:
        # --- risk-coverage (keep the most confident |z| fraction, use z_youden) ---
        print("\n=== Risk-coverage on test (abstain on least confident, |z - z_youden|) ===")
        order = np.argsort(-np.abs(zt - thr["z_youden"]))
        correct = (zt >= thr["z_youden"]) == (yt == 1)
        report["risk_coverage"] = {}
        for cov in [1.0, 0.9, 0.8, 0.7, 0.5]:
            acc = float(correct[order[:int(cov * len(zt))]].mean())
            report["risk_coverage"][str(cov)] = acc
            print(f"  coverage {cov:.0%}: accuracy {acc:.3f}")

    # --- reliability diagram ---
    fig, ax = plt.subplots(1, len(sets), figsize=(5 * len(sets), 4.5), sharey=True, squeeze=False)
    ax = ax[0]
    for a_, (name, _, _) in zip(ax, sets):
        for lbl, c in zip(["raw", f"calibrated (T={Tm:.2f}, b={bias:+.2f})"], curves[name]):
            if c:
                a_.plot([p for p, _, _ in c], [f for _, f, _ in c], "o-", label=lbl)
        a_.plot([0, 1], [0, 1], "k--", lw=0.8)
        a_.set(title=f"{name}  (T fit on val only)", xlabel="mean predicted P(AI)")
        a_.legend()
    ax[0].set_ylabel("observed fraction AI")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/reliability.png", dpi=140)

    with open(f"{out_dir}/calibration.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nSaved: {out_dir}/calibration.json, reliability.png")



if __name__ == "__main__":
    calibrate_main(sys.argv[1:], prog="calibration.py")
