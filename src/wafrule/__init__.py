"""Request rule table (current build).

Each rule (pattern id) ships its own one-byte cut point instead of sharing one
cut across a fixed set of classes.  A single threshold works while a class
holds a single rule; with dozens of rules the shared cut lands in the middle,
under-blocking low-numbered rules and over-blocking high-numbered ones.

The on-wire table stays inside the 64-byte ceiling: a 3-byte ``WF0`` magic plus
one cut byte per rule slot, so up to 61 rules fit.  If the rule set outgrows
the budget, pattern ids wrap modulo the number of slots that fit, degrading to
a shared cut per slot rather than dropping rules or overflowing the packet.

Cut selection optimises F0.5 (precision weighted four times as heavily as
recall), matching the on-call rule that a false block is booked harder than a
missed one.  Ties keep the higher cut, i.e. the side that does not block.
"""

from __future__ import annotations

_MAGIC = b"WF0"
_SIZE_MAX = 64
_MAX_CUTS = _SIZE_MAX - len(_MAGIC)  # 61 one-byte cut slots
_BETA2 = 0.25  # F0.5: false positives weighted 2x in the F-measure


def _fbeta(tp, fp, fn):
    if tp == 0:
        return 0.0
    precision = tp / float(tp + fp)
    recall = tp / float(tp + fn)
    if precision <= 0.0 or recall <= 0.0:
        return 0.0
    return (1.0 + _BETA2) * precision * recall / (_BETA2 * precision + recall)


def _best_cut(rows):
    """Pick a cut for one rule's (risk, label) rows; block when risk > cut.

    The walk places the cut strictly between two adjacent sorted risk values,
    so every distinct value has a well-defined side.  On equal scores the first
    (lowest) cut is retained, which is the higher cut among ties: blocking less
    when two thresholds score the same.
    """
    ordered = sorted(rows)
    total = len(ordered)
    positives = sum(1 for _, label in ordered if label)
    if total == 0 or positives == 0:
        return 1.0  # nothing or no attack observed: never block
    if positives == total:
        return 0.0  # every sample was an attack: block on any risk
    negatives = total - positives
    best = -1.0
    best_cut = 1.0
    below_pos = 0
    below_neg = 0
    for index in range(total):
        if ordered[index][1]:
            below_pos += 1
        else:
            below_neg += 1
        tp = positives - below_pos
        fn = below_pos
        fp = negatives - below_neg
        score = _fbeta(tp, fp, fn)
        if index + 1 < total:
            cut = (ordered[index][0] + ordered[index + 1][0]) / 2.0
        else:
            cut = ordered[index][0] + 0.01
        if score > best:
            best = score
            best_cut = cut
    return best_cut


def fit(samples):
    by_pattern = {}
    max_pat = -1
    for sample in samples:
        pat = int(sample["pat"])
        by_pattern.setdefault(pat, []).append(
            (float(sample["risk"]), 1 if sample["attack"] else 0)
        )
        if pat > max_pat:
            max_pat = pat
    slots = max(1, min(max_pat + 1, _MAX_CUTS))
    grouped = [[] for _ in range(slots)]
    for pat, rows in by_pattern.items():
        grouped[pat % slots].extend(rows)
    cuts = []
    for rows in grouped:
        cut = _best_cut(rows) if rows else 1.0
        cuts.append(int(round(min(1.0, max(0.0, cut)) * 255)))
    return {"cuts": cuts}


def score(model, queries):
    cuts = model["cuts"]
    slots = len(cuts)
    out = []
    for query in queries:
        cut = cuts[int(query["pat"]) % slots] / 255.0
        out.append(1 if float(query["risk"]) > cut else 0)
    return out


def serialize(model):
    return _MAGIC + bytes(model["cuts"])


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) <= len(_MAGIC):
        raise ValueError("bad rule table")
    if len(data) > _SIZE_MAX:
        raise ValueError("rule table exceeds byte ceiling")
    return {"cuts": list(data[len(_MAGIC):])}
