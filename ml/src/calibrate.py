"""Calibrate the classifier's confidence and derive a \"needs doctor review\" band."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from dataset import FracAtlasDataset
from gradcam import is_smoke_run, load_classifier


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((probs - y) ** 2))


def reliability_bins(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        sel = (probs >= lo) & (probs < hi if i < n_bins - 1 else probs <= hi)
        n = int(sel.sum())
        out.append({
            "bin": f"{lo:.1f}-{hi:.1f}",
            "n": n,
            "mean_predicted": round(float(probs[sel].mean()), 4) if n else None,
            "observed_rate": round(float(y[sel].mean()), 4) if n else None,
        })
    return out


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    total = 0.0
    for b in reliability_bins(probs, y, n_bins):
        if b["n"]:
            total += b["n"] * abs(b["mean_predicted"] - b["observed_rate"])
    return float(total / len(probs))


MAX_T = 20.0


def _require_both_classes(y: np.ndarray, what: str) -> None:
    if len(np.unique(y)) < 2:
        raise ValueError(f"{what} needs both classes in the split; got only {np.unique(y)}")


def fit_temperature(logits: np.ndarray, y: np.ndarray, max_iter: int = 200
                    ) -> tuple[float, bool]:
    _require_both_classes(y, "temperature scaling")
    z = torch.tensor(logits, dtype=torch.float64)
    t = torch.tensor(y, dtype=torch.float64)
    log_T = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.LBFGS([log_T], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = loss_fn(z / torch.exp(log_T), t)
        loss.backward()
        return loss

    opt.step(closure)
    T = float(torch.exp(log_T.detach()).item())
    saturated = not (1 / MAX_T <= T <= MAX_T)
    return float(min(max(T, 1 / MAX_T), MAX_T)), saturated


def fit_platt(logits: np.ndarray, y: np.ndarray, max_iter: int = 200) -> tuple[float, float]:
    _require_both_classes(y, "Platt scaling")
    z = torch.tensor(logits, dtype=torch.float64)
    t = torch.tensor(y, dtype=torch.float64)
    log_a = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.LBFGS([log_a, b], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = loss_fn(torch.exp(log_a) * z + b, t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_a.detach()).item()), float(b.detach().item())


def apply_linear(logits: np.ndarray, a: float, b: float = 0.0) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(a * logits + b)))


def apply_temperature(logits: np.ndarray, T: float) -> np.ndarray:
    return apply_linear(logits, 1.0 / T, 0.0)


def band_stats(probs: np.ndarray, y: np.ndarray, lo: float, hi: float) -> dict:
    decided = (probs < lo) | (probs > hi)
    n = len(probs)
    n_dec = int(decided.sum())
    pred = (probs > hi).astype(int)
    correct = int((pred[decided] == y[decided]).sum()) if n_dec else 0
    fn = int(((pred == 0) & (y == 1) & decided).sum())
    fp = int(((pred == 1) & (y == 0) & decided).sum())
    reviewed_pos = int((y[~decided] == 1).sum())
    tp = int(((pred == 1) & (y == 1) & decided).sum())
    n_pos = int((y == 1).sum())
    return {
        "lo": round(float(lo), 3),
        "hi": round(float(hi), 3),
        "coverage": round(n_dec / n, 4),
        "accuracy_on_decided": round(correct / n_dec, 4) if n_dec else 0.0,
        "n_decided": n_dec,
        "n_review": n - n_dec,
        "false_negatives_decided": fn,
        "false_positives_decided": fp,
        "true_positives_decided": tp,
        "fractures_sent_to_review": reviewed_pos,
        "n_positives": n_pos,
        "missed_fraction": round(fn / n_pos, 4) if n_pos else 0.0,
        "precision_decided": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
    }


def pick_review_band(probs: np.ndarray, y: np.ndarray,
                     max_missed_fraction: float = 0.05,
                     min_precision: float = 0.70,
                     min_coverage: float = 0.05,
                     step: float = 0.01) -> tuple[dict, bool]:
    grid = np.round(np.arange(0.0, 1.0 + step, step), 4)
    best = None
    for lo in grid:
        for hi in grid[grid >= lo]:
            s = band_stats(probs, y, lo, hi)
            if s["n_decided"] == 0:
                continue
            if s["coverage"] < min_coverage:
                continue
            if s["missed_fraction"] > max_missed_fraction:
                continue
            if s["true_positives_decided"] + s["false_positives_decided"] == 0:
                continue
            if s["precision_decided"] < min_precision:
                continue
            if best is None or (s["coverage"], -(s["hi"] - s["lo"])) > (
                    best["coverage"], -(best["hi"] - best["lo"])):
                best = s
    if best is not None:
        return best, True

    return band_stats(probs, y, 0.0, 1.0), False


def self_test() -> int:
    rng = np.random.default_rng(42)
    failures = []

    def check(name, ok, detail=""):
        print(f"  [{'ok ' if ok else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")
        if not ok:
            failures.append(name)

    z = rng.normal(0, 2.0, 20000)
    p_true = 1 / (1 + np.exp(-z))
    y = (rng.random(len(z)) < p_true).astype(float)
    T1, sat1 = fit_temperature(z, y)
    check("T = 1 on data that is already calibrated", abs(T1 - 1.0) < 0.1 and not sat1,
          f"T={T1:.4f}")
    check("ECE near 0 on the same data", ece(p_true, y) < 0.02, f"ECE={ece(p_true, y):.4f}")

    T2, _ = fit_temperature(z * 2, y)
    check("T = 2 recovered from deliberately doubled logits", abs(T2 - 2.0) < 0.15,
          f"T={T2:.4f}")
    over = 1 / (1 + np.exp(-z * 2))
    fixed = apply_temperature(z * 2, T2)
    check("temperature scaling lowers ECE", ece(fixed, y) < ece(over, y),
          f"{ece(over, y):.4f} -> {ece(fixed, y):.4f}")

    order_before = np.argsort(over)
    order_after = np.argsort(fixed)
    check("calibration does not reorder predictions",
          bool((order_before == order_after).all()))

    hand_p = np.full(10, 0.9)
    hand_y = np.array([1.0] * 5 + [0.0] * 5)
    check("ECE matches a hand-computed case", abs(ece(hand_p, hand_y) - 0.4) < 1e-9,
          f"ECE={ece(hand_p, hand_y):.4f}")

    shifted = z * 2 + 3.0
    a_hat, b_hat = fit_platt(shifted, y)
    check("Platt recovers the scale of shifted logits", abs(a_hat - 0.5) < 0.05,
          f"a={a_hat:.4f} (true 0.5)")
    check("Platt recovers the shift", abs(b_hat - (-1.5)) < 0.15, f"b={b_hat:.4f} (true -1.5)")
    T_sh, sat_sh = fit_temperature(shifted, y)
    e_platt = ece(apply_linear(shifted, a_hat, b_hat), y)
    e_temp = ece(apply_temperature(shifted, T_sh), y)
    check("Platt beats temperature on shifted logits", e_platt < e_temp,
          f"ECE {e_temp:.4f} -> {e_platt:.4f}")

    noise = rng.normal(0, 3, 4000)
    y_noise = (rng.random(4000) < 0.2).astype(float)
    _, saturated = fit_temperature(noise, y_noise)
    check("a useless model saturates the temperature cap", saturated)

    probs = np.array([0.02, 0.05, 0.08, 0.45, 0.50, 0.55, 0.92, 0.95, 0.98])
    labels = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    s, feasible = pick_review_band(probs, labels, max_missed_fraction=0.0,
                                   min_precision=1.0, min_coverage=0.05)
    check("band hides no fracture by sending the middle to review", feasible,
          f"lo={s['lo']} hi={s['hi']} cov={s['coverage']}")
    check("the three ambiguous cases are the ones reviewed", s["n_review"] == 3,
          f"n_review={s['n_review']}")
    check("no confident miss remains", s["false_negatives_decided"] == 0)

    _, feasible2 = pick_review_band(probs, labels, max_missed_fraction=0.0,
                                    min_precision=1.01)
    check("an unreachable precision floor returns feasible=False", not feasible2)

    flat = np.full(100, 0.5)
    flat_y = (np.arange(100) < 20).astype(float)
    s_flat, feasible_flat = pick_review_band(flat, flat_y)
    check("an uninformative model is not allowed to decide anything",
          not feasible_flat and s_flat["coverage"] == 0.0,
          f"coverage={s_flat['coverage']}")
    check("and it hides no fracture in the decided set",
          s_flat["false_negatives_decided"] == 0)

    corner = np.concatenate([np.full(5, 0.99), np.full(195, 0.5)])
    corner_y = np.concatenate([np.ones(5), (np.arange(195) < 40).astype(float)])
    _, feas_corner = pick_review_band(corner, corner_y, min_coverage=0.05)
    check("a 5-image perfect corner does not count as a usable band", not feas_corner)
    _, feas_nomin = pick_review_band(corner, corner_y, min_coverage=0.0)
    check("and it would have passed without the min-coverage guard", feas_nomin)

    neg = np.linspace(0.00, 0.40, 830)
    pos_found = np.linspace(0.60, 1.00, 120)
    pos_missed = np.linspace(0.05, 0.35, 50)
    maj = np.concatenate([neg, pos_found, pos_missed])
    maj_y = np.concatenate([np.zeros(830), np.ones(170)])

    collapsed = band_stats(maj, maj_y, 0.5, 0.5)
    check("the old rule's zero-width band really did look good on accuracy",
          collapsed["accuracy_on_decided"] >= 0.90 and collapsed["coverage"] == 1.0,
          f"acc={collapsed['accuracy_on_decided']} cov={collapsed['coverage']}")
    check("while confidently hiding 50 of 170 fractures",
          collapsed["false_negatives_decided"] == 50
          and collapsed["missed_fraction"] > 0.25,
          f"missed={collapsed['missed_fraction']}")

    s_maj, feas_maj = pick_review_band(maj, maj_y, max_missed_fraction=0.05,
                                       min_precision=0.70)
    check("the new rule finds a band on the same data", feas_maj)
    check("and refuses to collapse it to a plain threshold", s_maj["n_review"] > 0,
          f"n_review={s_maj['n_review']}")
    check("confident misses are held under the 5% cap",
          s_maj["missed_fraction"] <= 0.05,
          f"missed={s_maj['missed_fraction']} ({s_maj['false_negatives_decided']}/170)")
    check("confident fracture calls stay above the precision floor",
          s_maj["precision_decided"] >= 0.70, f"precision={s_maj['precision_decided']}")

    s_cry, _ = pick_review_band(maj, maj_y, max_missed_fraction=0.05, min_precision=0.70)
    cry = band_stats(maj, maj_y, 0.0, 0.0)
    check("the precision floor rejects a band that cries fracture at everything",
          cry["precision_decided"] < 0.70 and s_cry["precision_decided"] >= 0.70,
          f"cry={cry['precision_decided']} chosen={s_cry['precision_decided']}")

    try:
        fit_platt(rng.normal(0, 1, 50), np.ones(50))
        check("single-class split is rejected", False, "no error raised")
    except ValueError:
        check("single-class split is rejected", True)

    s2 = band_stats(probs, labels, 0.1, 0.9)
    check("decided + reviewed = all images", s2["n_decided"] + s2["n_review"] == len(probs))

    print(f"\n{len(failures)} failure(s)" if failures else "\nall calibration self-tests passed")
    return 1 if failures else 0


@torch.no_grad()
def collect_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    zs, ys = [], []
    for images, labels in loader:
        zs += model(images.to(device)).squeeze(1).cpu().tolist()
        ys += labels.tolist()
    return np.asarray(zs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--checkpoint", default="ml/models/best.pt", type=Path)
    ap.add_argument("--data-root", default="data/raw/FracAtlas", type=Path)
    ap.add_argument("--splits", default="data/splits", type=Path)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-missed-fraction", type=float, default=0.05,
                    help="of all fractures in the split, the largest share the band may "
                         "confidently call healthy")
    ap.add_argument("--min-precision", type=float, default=0.70,
                    help="of the cases the band confidently calls fractured, the smallest "
                         "share that must really be fractured")
    ap.add_argument("--min-coverage", type=float, default=0.05,
                    help="a band must decide at least this share of cases to count")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--out", default=Path("reports"), type=Path)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if not args.checkpoint.exists():
        print(f"Checkpoint not found: {args.checkpoint}. Train first (ml/src/train.py).")
        return 1

    device = torch.device("cpu")
    model, size, ck_args = load_classifier(args.checkpoint, device)
    smoke = is_smoke_run(ck_args)
    print(f"checkpoint {args.checkpoint} | input {size}")

    data = {}
    for split in ("val", "test"):
        ds = FracAtlasDataset(args.splits / f"{split}.csv", args.data_root, size,
                              train=False, limit=args.limit)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers)
        z, y = collect_logits(model, loader, device)
        data[split] = (z, y)
        print(f"  {split}: {len(y)} images, {int(y.sum())} fractured")

    z_val, y_val = data["val"]
    z_test, y_test = data["test"]

    T, saturated = fit_temperature(z_val, y_val)
    a_platt, b_platt = fit_platt(z_val, y_val)
    cands = {
        "temperature": (1.0 / T, 0.0),
        "platt": (a_platt, b_platt),
    }
    val_nll = {k: nll(apply_linear(z_val, a, b), y_val) for k, (a, b) in cands.items()}
    method = min(val_nll, key=val_nll.get)
    a_sel, b_sel = cands[method]

    def summarise(p, y):
        return {"ece": round(ece(p, y, args.bins), 4), "nll": round(nll(p, y), 4),
                "brier": round(brier(p, y), 4)}

    p_test_before = apply_linear(z_test, 1.0, 0.0)
    p_test_after = apply_linear(z_test, a_sel, b_sel)
    p_val_after = apply_linear(z_val, a_sel, b_sel)
    before = summarise(p_test_before, y_test)
    after = summarise(p_test_after, y_test)
    per_method = {k: summarise(apply_linear(z_test, a, b), y_test) for k, (a, b) in cands.items()}

    band, feasible = pick_review_band(p_val_after, y_val,
                                      max_missed_fraction=args.max_missed_fraction,
                                      min_precision=args.min_precision,
                                      min_coverage=args.min_coverage)
    test_band = band_stats(p_test_after, y_test, band["lo"], band["hi"])

    print("\n--- CALIBRATION (fitted on val, metrics on test) ---")
    print(f"  temperature T               {T:.4f}"
          + ("  !! hit the cap: squashing everything to 0.5 beats the model's own "
             "scores, so temperature scaling has nothing to work with here"
             if saturated else
             f"   ({'overconfident' if T > 1 else 'underconfident'})"))
    print(f"  Platt a, b                  {a_platt:.4f}, {b_platt:.4f}"
          f"   (b < 0 undoes the pos_weight shift)" if b_platt < 0 else
          f"  Platt a, b                  {a_platt:.4f}, {b_platt:.4f}")
    print(f"  val NLL                     "
          + "   ".join(f"{k} {v:.4f}" for k, v in val_nll.items())
          + f"   -> chose {method.upper()}")
    for k in ("ece", "nll", "brier"):
        print(f"  {k.upper():<8} raw -> calibrated  {before[k]:.4f} -> {after[k]:.4f}")
    print("\n  reliability (calibrated, test): predicted vs observed")
    for b in reliability_bins(p_test_after, y_test, args.bins):
        if b["n"]:
            print(f"    {b['bin']}  n={b['n']:>4}  said {b['mean_predicted']:.3f}  "
                  f"was {b['observed_rate']:.3f}")

    print(f"\n--- REVIEW BAND (chosen on val: at most {args.max_missed_fraction:.0%} of "
          f"fractures confidently missed, confident fracture calls at least "
          f"{args.min_precision:.0%} precise, min coverage {args.min_coverage}) ---")
    if not feasible:
        print("  !! no band on val meets both conditions, so the model decides nothing and "
              "every case goes to a doctor. Raise --max-missed-fraction or lower "
              "--min-precision to trade safety for coverage.")
    print(f"  band                        <{band['lo']:.2f} = no fracture, "
          f">{band['hi']:.2f} = fracture, between = needs doctor review")
    for label, st in (("val ", band), ("test", test_band)):
        print(f"  {label}: decides {st['coverage'] * 100:5.1f}%, "
              f"accuracy {st['accuracy_on_decided']:.4f} on those, "
              f"{st['n_review']:>3} to review, "
              f"{st['false_negatives_decided']:>2} of {st['n_positives']} fractures missed "
              f"({st['missed_fraction']:.1%}), "
              f"precision {st['precision_decided']:.4f}")

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "checkpoint": str(args.checkpoint),
        "method_chosen_on_val": method,
        "temperature": round(T, 4),
        "temperature_saturated": saturated,
        "platt": {"a": round(a_platt, 4), "b": round(b_platt, 4)},
        "val_nll_by_method": {k: round(v, 4) for k, v in val_nll.items()},
        "test_by_method": per_method,
        "band_criterion": "max_missed_fraction + min_precision, chosen on val",
        "max_missed_fraction": args.max_missed_fraction,
        "min_precision": args.min_precision,
        "min_coverage": args.min_coverage,
        "band_feasible_on_val": feasible,
        "test_before_calibration": before,
        "test_after_calibration": after,
        "reliability_test_after": reliability_bins(p_test_after, y_test, args.bins),
        "band_on_val": band,
        "band_on_test": test_band,
    }
    if smoke:
        report["WARNING"] = (
            f"Smoke checkpoint: {ck_args.get('epochs')} epochs, input {size}px, "
            f"--limit {ck_args.get('limit')}. These numbers prove the calibration code "
            "runs; they say nothing about the model. Re-run after real training."
        )
        print(f"\n  !! {report['WARNING']}")
    (args.out / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    serving = {"method": method, "a": round(a_sel, 6), "b": round(b_sel, 6),
               "review_lo": band["lo"], "review_hi": band["hi"],
               "checkpoint": str(args.checkpoint), "smoke_model": smoke}
    (args.checkpoint.parent / "calibration.json").write_text(
        json.dumps(serving, indent=2), encoding="utf-8")

    if not args.no_figure:
        write_reliability_figure(p_test_before, p_test_after, y_test, args.bins,
                                 args.out / "figures" / "reliability.png", method)
    print(f"\nwritten {args.out / 'calibration.json'}")
    print(f"written {args.checkpoint.parent / 'calibration.json'} (for the API)")
    return 0


def write_reliability_figure(p_before, p_after, y, n_bins: int, path: Path,
                             method: str = "calibrated") -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping the reliability diagram")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="#9AA9B8", linewidth=1, label="perfect")
    for probs, colour, label in ((p_before, "#FF9A8A", "raw sigmoid"),
                                 (p_after, "#2DD4BF", f"after {method}")):
        xs, ys = [], []
        for b in reliability_bins(probs, y, n_bins):
            if b["n"]:
                xs.append(b["mean_predicted"])
                ys.append(b["observed_rate"])
        ax.plot(xs, ys, "o-", color=colour, label=label)
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed fracture rate")
    ax.set_title("Reliability diagram (test)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"written {path}")


if __name__ == "__main__":
    raise SystemExit(main())
