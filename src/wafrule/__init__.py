"""Request rule table (current build).

The rule set is split into six groups and each group ships one cut point, which
keeps the table at a handful of bytes and is exact while a group holds a single
rule.  A group with several rules has to share, so the cut lands in the middle.
"""

from __future__ import annotations

_CLASSES = 6
_MAGIC = b"WF0"


def _best_cut(rows):
    ordered = sorted(rows)
    total = len(ordered)
    positives = sum(1 for _, label in ordered if label)
    if total == 0 or positives == 0:
        return 1.0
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
        denom = 2 * tp + fp + fn
        score = (2.0 * tp) / denom if denom else 0.0
        if score > best:
            best = score
            if index + 1 < total:
                best_cut = (ordered[index][0] + ordered[index + 1][0]) / 2.0
            else:
                best_cut = ordered[index][0] + 0.01
    return best_cut


def fit(samples):
    rows = [[] for _ in range(_CLASSES)]
    for sample in samples:
        cls = int(sample["pat"]) % _CLASSES
        rows[cls].append((float(sample["risk"]), 1 if sample["attack"] else 0))
    cuts = []
    for cls in range(_CLASSES):
        cut = _best_cut(rows[cls]) if rows[cls] else 1.0
        cuts.append(int(round(min(1.0, max(0.0, cut)) * 255)))
    return {"cuts": cuts}


def score(model, queries):
    cuts = model["cuts"]
    out = []
    for query in queries:
        cut = cuts[int(query["pat"]) % _CLASSES] / 255.0
        out.append(1 if float(query["risk"]) > cut else 0)
    return out


def serialize(model):
    return _MAGIC + bytes(model["cuts"])


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) != len(_MAGIC) + _CLASSES:
        raise ValueError("bad rule table")
    return {"cuts": list(data[len(_MAGIC):])}
