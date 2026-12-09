"""Multi-seed stress test for the per-pattern F0.5 table.

Run with: python3 -I scratch/stress.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scratch"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import test_public as tp  # noqa: E402
from proto import fit, score, MAGIC  # noqa: E402


def one(seed, beta2, **kw):
    work = tp.make_workload(seed, **kw)
    model = fit(work["samples"], beta2)
    preds = score(model, work["queries"])
    q = tp.quality_of(preds, work["truth"], work["queries"])
    fp = sum(1 for p, t in zip(preds, work["truth"]) if p and not t)
    fn = sum(1 for p, t in zip(preds, work["truth"]) if p == 0 and t)
    neg = sum(1 for t in work["truth"] if not t)
    pos = sum(1 for t in work["truth"] if t)
    return q, len(MAGIC) + len(model["cuts"]), fp / neg, fn / pos


SCENARIOS = [
    dict(dist=0, space=42),
    dict(dist=1, space=48),
    dict(dist=2, space=54),
    dict(dist=3, space=48, n_samples=2000, n_queries=800),
    dict(dist=0, space=6, n_samples=260, n_queries=120),
    dict(dist=1, space=30),
    dict(dist=2, space=70),
]

rng = random.Random(2026)
for kw in SCENARIOS:
    qs, sizes, fprs, fnrs = [], [], [], []
    for _ in range(40):
        seed = rng.randrange(10_000)
        q, size, fpr, fnr = one(seed, 0.25, **kw)
        qs.append(q)
        sizes.append(size)
        fprs.append(fpr)
        fnrs.append(fnr)
    print(
        f"kw={str(kw):48s} q[min={min(qs):.4f} med={sorted(qs)[20]:.4f} max={max(qs):.4f}] "
        f"size={set(sizes)} FPR[med={sorted(fprs)[20]:.4f} max={max(fprs):.4f}] "
        f"FNR[med={sorted(fnrs)[20]:.4f} max={max(fnrs):.4f}] "
        f"below0.92={sum(1 for q in qs if q < 0.92)}/40"
    )
