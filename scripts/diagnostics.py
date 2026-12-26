"""Post-hoc word errors and symbol support from local pilot predictions. Print aggregates only."""
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

from nol_asr.check_data import ARMS, STORES, TESTS
from nol_asr.errors import missed, wer
from nol_asr.scoring import cer

RUNS = Path('runs/pilot')
GROUPS = ('more_turkic', 'comparable', 'more_control', 'spaces')


def phones(store):
    return [row['phones'] for row in json.loads((STORES / store / 'index.json').read_text())]


def group(symbol, labels):
    """The same rule in both directions: at least twice as many training labels in one mixture."""
    turkic, control = labels['turkic'][symbol], labels['control'][symbol]
    if symbol == ' ':
        return 'spaces'
    if turkic >= 2 * control:
        return 'more_turkic'
    return 'more_control' if control >= 2 * turkic else 'comparable'


def breakdown(refs, runs, groups, gaps_first=False):
    """Points of CER per group and mixture, averaged over seeds. The rest of CER is insertions."""
    total, points = sum(map(len, refs)), {}
    for arm, seeds in runs.items():
        counts = Counter()
        for hyps in seeds:
            for ref, hyp in zip(refs, hyps, strict=True):
                counts.update(groups[c] for c, bad in zip(ref, missed(ref, hyp, gaps_first)) if bad)
        points[arm] = {g: 100 * counts[g] / total / len(seeds) for g in GROUPS}
        points[arm]['insertions'] = fmean(cer(refs, h) for h in seeds) - sum(points[arm].values())
    return points


def main():
    labels = {arm: Counter(c for lang in langs for p in phones(f'{lang}_train') for c in p)
              for arm, langs in ARMS.items()}
    saved = json.loads((RUNS / 'result.json').read_text())
    references = {test: phones(test) for test in TESTS}
    symbols = sorted({c for refs in references.values() for r in refs for c in r})
    groups = {c: group(c, labels) for c in symbols}
    shares = {test: Counter(c for r in refs for c in r) for test, refs in references.items()}
    table = {c: {'group': groups[c], 'turkic_labels': labels['turkic'][c], 'control_labels': labels['control'][c],
                 **{test: round(100 * n[c] / n.total(), 2) for test, n in shares.items()}} for c in symbols}
    tests = {}
    for test, refs in references.items():
        runs = {arm: [json.loads((RUNS / f'{arm}_{seed}/{test}.json').read_text()) for seed in (1, 2, 3)]
                for arm in ARMS}
        for arm, seeds in runs.items():
            np.testing.assert_allclose([cer(refs, h) for h in seeds], saved[test]['full']['cer'][arm], atol=1e-10)
        points, other = breakdown(refs, runs, groups), breakdown(refs, runs, groups, gaps_first=True)
        parts = {}
        for g in (*GROUPS, 'insertions'):
            parts[g] = {'gap_points': points['control'][g] - points['turkic'][g],
                        'gap_points_other_ties': other['control'][g] - other['turkic'][g]}
            if g != 'insertions':
                share = sum(n for c, n in shares[test].items() if groups[c] == g) / shares[test].total()
                parts[g] |= {'percent_of_references': 100 * share,
                             'missed_percent': {arm: points[arm][g] / share for arm in ARMS}}
        np.testing.assert_allclose(sum(p['gap_points'] for p in parts.values()),
                                   saved[test]['full']['control_minus_turkic'][0], atol=1e-9)
        word_errors = {arm: [wer(refs, h) for h in seeds] for arm, seeds in runs.items()}
        tests[test] = {
            'words': sum(len(r.split()) for r in refs),
            'wer': word_errors, 'mean_wer': {arm: fmean(v) for arm, v in word_errors.items()},
            'error_free_clips': {arm: [sum(map(str.__eq__, refs, h)) for h in seeds] for arm, seeds in runs.items()},
            'gap_by_symbol_support': parts,
        }
    print(json.dumps({'post_hoc': True, 'tests': tests, 'symbols': table}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
