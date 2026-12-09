"""Request rule table (current build).

Each rule used to share one cut point with five neighbours, which is exact only
while the rule set is tiny.  At full width a shared cut sits in the middle: rules
with a low natural threshold leak, rules with a high one over-block.  The table
below gives every rule its own cut instead, which is what the byte budget
actually allows: one byte per live rule plus a one-byte format header.

The cut for a rule is the point that maximises the deployment score
(``2*tp / (2*tp + fp + fn)``, i.e. F-beta with beta = 0.5) on that rule's
training traffic, quantised to the byte grid.  Rules that received no training
traffic at all store the sentinel ``_NEVER``; risks never exceed 1.0, so such a
rule stays quiet rather than guessing.

Rollout note: this build keeps the same public surface (``fit`` / ``score`` /
``serialize`` / ``deserialize``) and the same payload ceiling, so a bad version
is rolled back by restoring the previous bytes.
"""

from __future__ import annotations

_MAGIC = b"W"
_MAX_BYTES = 64
_NEVER = 255  # risk never exceeds 1.0, so this cut can never fire


def _score(tp, fp, fn):
    """Precision-weighted score; recall costs a quarter of a false positive."""
    if tp <= 0:
        return 0.0
    denom = 1.25 * tp + fp + 0.25 * fn
    return 1.25 * tp / denom if denom > 0 else 0.0


def _best_cut(rows):
    """Best cut (byte value) for one rule's rows, or ``None`` if it has none."""
    total = len(rows)
    if total == 0:
        return None
    ordered = sorted(rows)
    positives = sum(1 for _, label in ordered if label)
    if positives == 0:
        # Never fire: the empty-tail cut is optimal and costs no margin.
        return _NEVER

    best = _score(0, total - positives, positives)  # cut above every value
    best_cut = _NEVER
    above_pos = 0
    above_neg = 0
    for index in range(total - 1, -1, -1):
        risk, label = ordered[index]
        if label:
            above_pos += 1
        else:
            above_neg += 1
        score = _score(above_pos, above_neg, positives - above_pos)
        if score > best:
            best = score
            if index > 0:
                cut = (ordered[index - 1][0] + risk) / 2.0
            else:
                cut = risk - 0.01
            best_cut = int(round(min(1.0, max(0.0, cut)) * 255))
    return best_cut


def fit(samples):
    by_pat = {}
    for sample in samples:
        by_pat.setdefault(int(sample["pat"]), []).append(
            (float(sample["risk"]), 1 if sample["attack"] else 0)
        )
    top = max(by_pat) if by_pat else 0
    cuts = [_NEVER] * (top + 1)
    for pat, rows in by_pat.items():
        cut = _best_cut(rows)
        if cut is not None:
            cuts[pat] = cut
    return {"cuts": cuts}


def score(model, queries):
    cuts = model["cuts"]
    top = len(cuts) - 1
    out = []
    for query in queries:
        pat = int(query["pat"])
        cut = cuts[pat] if 0 <= pat <= top else _NEVER
        out.append(1 if float(query["risk"]) > cut / 255.0 else 0)
    return out


def serialize(model):
    cuts = model["cuts"]
    if len(cuts) + len(_MAGIC) > _MAX_BYTES:
        raise ValueError("rule table exceeds the byte ceiling")
    return _MAGIC + bytes(cuts)


def deserialize(data):
    raw = bytes(data)
    if len(raw) < len(_MAGIC) + 1 or not raw.startswith(_MAGIC):
        raise ValueError("bad rule table")
    cuts = list(raw[len(_MAGIC):])
    return {"cuts": cuts}
