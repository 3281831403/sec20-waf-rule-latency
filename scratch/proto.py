"""Prototype: per-pattern one-byte cut table, F1 vs F0.5 cut criteria.

Run with: python3 -I scratch/proto.py
Standard library only; workload generator imported from the public test.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import test_public as tp  # noqa: E402

MAGIC = b"WF0"
BUDGET = 64
MAX_CUTS = BUDGET - len(MAGIC)  # 61 cut bytes available


def fbeta(tp, fp, fn, beta2):
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    if prec <= 0.0 or rec <= 0.0:
        return 0.0
    return (1 + beta2) * prec * rec / (beta2 * prec + rec)


def best_cut(rows, beta2):
    """Rows: list of (risk, label 0/1). Block when risk > cut.

    Walk cut positions: after processing index i, the cut sits between
    ordered[i] and ordered[i+1], so rows [0..i] are below the cut (pred 0).
    Ties keep the higher cut (fewer false blocks).
    """
    ordered = sorted(rows)
    total = len(ordered)
    positives = sum(label for _, label in ordered)
    if total == 0:
        return 1.0
    if positives == 0:
        return 1.0  # never block when no attack seen: zero false blocks
    if positives == total:
        return 0.0
    negatives = total - positives
    best_score = -1.0
    best_cut = 1.0
    below_pos = 0
    below_neg = 0
    for i in range(total):
        if ordered[i][1]:
            below_pos += 1
        else:
            below_neg += 1
        # cut between ordered[i] and ordered[i+1]; below = rows [0..i]
        fn = below_pos
        fp = negatives - below_neg
        tp = positives - below_pos
        score = fbeta(tp, fp, fn, beta2)
        if i + 1 < total:
            cut = (ordered[i][0] + ordered[i + 1][0]) / 2.0
        else:
            cut = ordered[i][0] + 0.01
        cut = min(1.0, max(0.0, cut))
        if score > best_score:  # strict: ties keep the higher cut -> fewer FP
            best_score = score
            best_cut = cut
    return best_cut


def fit(samples, beta2):
    by_pat = {}
    for s in samples:
        by_pat.setdefault(int(s["pat"]), []).append(
            (float(s["risk"]), 1 if s["attack"] else 0)
        )
    n = max(by_pat) + 1
    mod = min(n, MAX_CUTS)  # overflow: wrap modulo the available byte slots
    grouped = [[] for _ in range(mod)]
    for pat, rows in by_pat.items():
        grouped[pat % mod].extend(rows)
    cuts = []
    for rows in grouped:
        cut = best_cut(rows, beta2) if rows else 1.0
        cuts.append(int(round(min(1.0, max(0.0, cut)) * 255)))
    return {"cuts": cuts, "mod": mod}


def score(model, queries):
    cuts = model["cuts"]
    mod = model["mod"]
    out = []
    for q in queries:
        cut = cuts[int(q["pat"]) % mod] / 255.0
        out.append(1 if float(q["risk"]) > cut else 0)
    return out


def evaluate(seed, beta2, **kw):
    work = tp.make_workload(seed, **kw)
    model = fit(work["samples"], beta2)
    preds = score(model, work["queries"])
    q = tp.quality_of(preds, work["truth"], work["queries"])
    tp_n = fp = fn = tn = 0
    for p, t in zip(preds, work["truth"]):
        if p and t:
            tp_n += 1
        elif p and not t:
            fp += 1
        elif t and not p:
            fn += 1
        else:
            tn += 1
    size = len(MAGIC) + len(model["cuts"])
    return {
        "quality": q,
        "size": size,
        "fp_rate": fp / max(1, fp + tn),
        "fn_rate": fn / max(1, fn + tp_n),
        "mod": model["mod"],
        "n_cuts": len(model["cuts"]),
    }


CASES = [
    ("mixed  space=42", 71, dict(dist=0, space=42)),
    ("low    space=48", 72, dict(dist=1, space=48)),
    ("high   space=54", 73, dict(dist=2, space=54)),
    ("wide   space=48", 74, dict(dist=3, space=48, n_samples=2000, n_queries=800)),
    ("stable space=42", 75, dict(dist=1, space=42)),
    ("bench-small s=6", 7000, dict(dist=0, space=6, n_samples=260, n_queries=120)),
    ("bench-large s=42", 7000, dict(dist=0, space=42, n_samples=1400, n_queries=560)),
    ("bench-large s=54", 7017, dict(dist=2, space=54, n_samples=1800, n_queries=720)),
    ("bench-large s=48", 7034, dict(dist=1, space=48, n_samples=1600, n_queries=640)),
    ("overflow s=70", 81, dict(dist=0, space=70)),
    ("overflow s=120", 82, dict(dist=2, space=120)),
]

for beta2, name in ((1.0, "F1 cut"), (0.25, "F0.5 cut")):
    print(f"=== {name} ===")
    for label, seed, kw in CASES:
        r = evaluate(seed, beta2, **kw)
        print(
            f"  {label:18s} q={r['quality']:.4f} size={r['size']:2d} "
            f"FPR={r['fp_rate']:.4f} FNR={r['fn_rate']:.4f} cuts={r['n_cuts']}"
        )
    print()
