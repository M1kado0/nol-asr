"""Error rates and intervals. All text is in the shared alphabet."""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

_COARSE = str.maketrans("qʁɯæŋ", "kɡian")


def coarse(phones):
    """Merge the sound pairs that control languages mostly lack."""
    return phones.translate(_COARSE)


@lru_cache(maxsize=65536)
def edit_distance(a, b):
    if not a or not b:
        return len(a) + len(b)
    b_codes = np.array([ord(c) for c in b])
    steps = np.arange(len(b) + 1)
    row = steps.copy()
    for i, c in enumerate(a, 1):
        best = np.minimum(row[1:] + 1, row[:-1] + (b_codes != ord(c)))
        row = np.concatenate([[i], best])
        # Insertions run left to right: row[j] = min over k<=j of row[k] + (j-k).
        row = np.minimum.accumulate(row - steps) + steps
    return int(row[-1])


def _errors(refs, hyps):
    return np.array([edit_distance(r, h) for r, h in zip(refs, hyps, strict=True)], float)


def cer(refs, hyps):
    """Character error rate in percent, pooled over the corpus. Spaces count."""
    return 100 * _errors(refs, hyps).sum() / sum(map(len, refs))


def mismatched_cer(refs, hyps):
    """Historical shift. A different clip can still have the same sentence."""
    shift = max(1, len(refs) // 2)
    return cer(refs, hyps[shift:] + hyps[:shift])


def duration_control(frames, sentences):
    """Return shared one-to-one assignments and duration diagnostics (PILOT.md)."""
    keys = [' '.join(s.casefold().split()) for s in sentences]
    if not len(frames) or len(keys) != len(frames) or min(frames) <= 0:
        raise ValueError('expected one positive duration per sentence')
    bins = []
    for i in sorted(range(len(frames)), key=frames.__getitem__):
        if not bins or len(bins[-1]) == 10 or frames[i] * 100 > frames[bins[-1][0]] * 105:
            bins.append([])
        bins[-1].append(i)

    pos = 0
    while pos < len(bins):
        block = bins[pos]
        largest = max(Counter(keys[i] for i in block).values())
        if 2 * largest <= len(block):
            pos += 1
            continue
        if len(bins) == 1:
            raise ValueError('no complete different-sentence assignment')
        pos = min(pos, len(bins) - 2)
        bins[pos].extend(bins.pop(pos + 1))

    rng = np.random.Generator(np.random.PCG64(0))
    draws = np.empty((100, len(keys)), dtype=int)
    for block in bins:
        groups = defaultdict(list)
        for i in block:
            groups[keys[i]].append(i)
        groups = list(groups.values())
        largest = max(map(len, groups))
        for row in draws:
            rng.shuffle(groups)
            for group in groups:
                rng.shuffle(group)
            order = [i for group in groups for i in group]
            # Both rotation arcs are at least as long as any one sentence group.
            offset = rng.integers(largest, len(order) - largest + 1)
            row[order] = np.roll(order, offset)
    lengths = np.asarray(frames)
    delta = np.abs(lengths[draws] - lengths) / 100
    labels = np.asarray(keys)
    coverage = float(np.mean(labels[draws] != labels))
    if coverage != 1 or not np.all(np.sort(draws, axis=1) == np.arange(len(keys))):
        raise ValueError('invalid duration assignments')
    return draws, dict(coverage=coverage, draws=len(draws), mean_seconds=float(delta.mean()),
                       p95_seconds=float(np.percentile(delta, 95)), max_seconds=float(delta.max()))


def paired_gap(refs, runs_a, runs_b, groups, samples=2000, seed=0):
    """CER(B) minus CER(A), averaged over seeds, with a 95% interval.

    The interval resamples groups (sentences), so repeated readings of one
    sentence stay together. It does not include the spread between seeds.
    """
    groups = np.unique(np.asarray(groups), return_inverse=True)[1]
    n = groups.max() + 1
    total = lambda values: np.bincount(groups, weights=values, minlength=n)
    diff = total(np.mean([_errors(refs, r) for r in runs_b], 0) - np.mean([_errors(refs, r) for r in runs_a], 0))
    length = total(np.array([len(r) for r in refs], float))
    draws = np.random.default_rng(seed).integers(0, n, (samples, n))
    spread = 100 * diff[draws].sum(1) / length[draws].sum(1)
    low, high = np.percentile(spread, [2.5, 97.5])
    return 100 * diff.sum() / length.sum(), low, high
