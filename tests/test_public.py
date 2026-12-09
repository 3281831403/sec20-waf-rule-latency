"""Public acceptance tests for sec20-waf-rule-latency.

Every case restores the shipped table from its bytes and only then scores, so
the byte ceiling and the quality floor are both checked in the same run.
"""

from __future__ import annotations

import random

import wafrule as mod

QUALITY_MIN = 0.92
SIZE_MAX = 64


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

def test_mixed_rule_traffic():
    _assert_balanced(71, dist=0, space=42)

def test_low_scoring_rule_traffic():
    _assert_balanced(72, dist=1, space=48)

def test_high_scoring_rule_traffic():
    _assert_balanced(73, dist=2, space=54)

def test_wide_rule_set():
    _assert_balanced(74, dist=3, space=48, n_samples=2000, n_queries=800)

def test_rule_table_is_stable():
    first = measure(mod, 75, dist=1, space=42)
    second = measure(mod, 75, dist=1, space=42)
    assert first == second
    assert first[0] >= QUALITY_MIN
    assert first[1] <= SIZE_MAX
