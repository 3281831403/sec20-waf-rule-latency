"""Benchmark the current build at two workload scales.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large

Standard library only.  Prints measured quality and size next to both
acceptance thresholds, with a verdict per case.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import wafrule as mod

QUALITY_MIN = 0.92
SIZE_MAX = 64

SCALES = {
    "small": [
        {"dist": 0, "kwargs": {"space": 6, "n_samples": 260, "n_queries": 120}},
    ],
    "large": [
        {"dist": 0, "kwargs": {"space": 42, "n_samples": 1400, "n_queries": 560}},
        {"dist": 2, "kwargs": {"space": 54, "n_samples": 1800, "n_queries": 720}},
        {"dist": 1, "kwargs": {"space": 48, "n_samples": 1600, "n_queries": 640}},
    ],
}


def _cut_for(pat, dist):
    base = 0.20 + 0.06 * ((pat * 5) % 9)
    base += (0.0, -0.06, 0.08, -0.03)[dist % 4]
    return min(0.85, max(0.10, base))


def make_workload(seed, dist=0, n_samples=None, n_queries=None, space=None):
    if space is None:
        space = 48
    if n_samples is None:
        n_samples = space * 26
    if n_queries is None:
        n_queries = space * 10
    rng = random.Random(seed)
    cuts = [_cut_for(pat, dist) for pat in range(space)]

    def draw():
        pat = rng.randrange(space)
        value = rng.random()
        hot = 1 if value > cuts[pat] else 0
        if abs(value - cuts[pat]) < 0.05 and rng.random() < 0.22:
            hot = 1 - hot
        return pat, value, hot

    samples = []
    for _ in range(n_samples):
        pat, value, hot = draw()
        samples.append({"pat": pat, "risk": value, "attack": hot})
    queries = []
    truth = []
    for _ in range(n_queries):
        pat, value, hot = draw()
        queries.append({"pat": pat, "risk": value})
        truth.append(hot)
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth, queries):
    tp = fp = fn = 0
    for pred, want in zip(preds, truth):
        if pred and want:
            tp += 1
        elif pred and not want:
            fp += 1
        elif want and not pred:
            fn += 1
    if tp == 0:
        return 0.0
    precision = tp / float(tp + fp)
    recall = tp / float(tp + fn)
    beta2 = 0.25
    if precision <= 0.0 or recall <= 0.0:
        return 0.0
    return (1.0 + beta2) * precision * recall / (beta2 * precision + recall)



def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value in (0, 1)


def measure(module, seed, **kw):
    work = make_workload(seed, **kw)
    model = module.fit(work["samples"])
    data = module.serialize(model)
    assert isinstance(data, (bytes, bytearray)), "serialize must return bytes"
    assert len(data) > 0
    restored = module.deserialize(bytes(data))
    before = module.score(model, work["queries"])
    preds = module.score(restored, work["queries"])
    assert preds == before, "the restored table must behave the same"
    _check_shape(preds, work["queries"])
    return quality_of(preds, work["truth"], work["queries"]), len(data)


def _assert_balanced(seed, **kw):
    quality, size = measure(mod, seed, **kw)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX


def run(scale):
    cases = SCALES[scale]
    print("scale=%s cases=%d" % (scale, len(cases)))
    bad = 0
    for index, case in enumerate(cases):
        dist = case["dist"]
        params = dict(case["kwargs"])
        seed = 7000 + 17 * index
        quality, size = measure(mod, seed, dist=dist, **params)
        quality_ok = quality >= QUALITY_MIN
        size_ok = size <= SIZE_MAX
        print(
            "  dist=%d space=%s quality=%.4f (min %.2f %s) size=%d (max %d %s) %s"
            % (
                dist,
                params.get("space", "-"),
                quality,
                QUALITY_MIN,
                "ok" if quality_ok else "FAIL",
                size,
                SIZE_MAX,
                "ok" if size_ok else "FAIL",
                "ok" if quality_ok and size_ok else "FAIL",
            )
        )
        if not (quality_ok and size_ok):
            bad += 1
    print("  summary: %d/%d cases pass" % (len(cases) - bad, len(cases)))
    return 0 if bad == 0 else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="benchmark the current build")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    return run(args.scale)


if __name__ == "__main__":
    sys.exit(main())
