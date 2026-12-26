"""Post-hoc error analysis. The frozen pilot scoring in scoring.py does not use it."""

import numpy as np

from .scoring import edit_distance


def wer(refs, hyps):
    """Word error rate in percent, pooled over the corpus. Words are in the shared alphabet."""
    codes, errors, words = {}, 0, 0
    for pair in zip(refs, hyps, strict=True):
        # One character per distinct word lets the character distance count words.
        ref, hyp = ("".join(chr(codes.setdefault(w, len(codes) + 1)) for w in text.split()) for text in pair)
        errors += edit_distance(ref, hyp)
        words += len(ref)
    return 100 * errors / words


def missed(ref, hyp, gaps_first=False):
    """For each reference symbol, whether a minimal alignment replaces or drops it.

    Several alignments can be minimal. Ties go to pairing symbols, or to insertions
    and deletions with `gaps_first`. Comparing both shows how much a result depends on ties.
    """
    codes, steps = np.array([ord(c) for c in hyp], int), np.arange(len(hyp) + 1)
    table = [steps]
    for i, c in enumerate(ref, 1):
        row = np.concatenate([[i], np.minimum(table[-1][1:] + 1, table[-1][:-1] + (codes != ord(c)))])
        table.append(np.minimum.accumulate(row - steps) + steps)
    out, i, j = [False] * len(ref), len(ref), len(hyp)
    while i:
        cost = table[i][j]
        pair = j > 0 and cost == table[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1])
        drop = cost == table[i - 1][j] + 1
        insert = j > 0 and cost == table[i][j - 1] + 1
        if pair and not (gaps_first and (drop or insert)):
            i, j = i - 1, j - 1
            out[i] = ref[i] != hyp[j]
        elif insert and (gaps_first or not drop):
            j -= 1
        else:
            i -= 1
            out[i] = True
    return out
