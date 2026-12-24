"""Error rates and intervals. All text is in the shared alphabet."""

import numpy as np

_COARSE = str.maketrans("qʁɯæŋ", "kɡian")


def coarse(phones):
    """Merge the sound pairs that control languages mostly lack."""
    return phones.translate(_COARSE)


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
    """Floor: every output is scored against another clip's reference."""
    shift = max(1, len(refs) // 2)
    return cer(refs, hyps[shift:] + hyps[:shift])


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
