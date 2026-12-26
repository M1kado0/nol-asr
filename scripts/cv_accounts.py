"""Post-hoc Kyrgyz CV sensitivity from local predictions. Print aggregates only."""
import json
from pathlib import Path

import numpy as np

from nol_asr.scoring import cer, paired_gap

stores = Path('data/stores')
runs = Path('runs/pilot')


def index(name):
    return json.loads((stores / name / 'index.json').read_text())


def main():
    known = {row['speaker'] for lang in ('kaa', 'uz', 'tr', 'ka', 'hu', 'cy')
             for row in index(lang + '_train') if row['speaker']}
    rows = index('ky_cv_test')
    accounts = [row['speaker'] for row in rows]
    if not all(accounts):
        raise ValueError('Missing CV account')
    saved = json.loads((runs / 'result.json').read_text())['ky_cv_test']['full']
    predictions = {}
    for arm in ('turkic', 'control'):
        predictions[arm] = [json.loads((runs / f'{arm}_{i}/ky_cv_test.json').read_text())
                            for i in (1, 2, 3)]
        if any(len(h) != len(rows) for h in predictions[arm]):
            raise ValueError('Prediction count mismatch')

    def summary(ids):
        refs = [rows[i]['phones'] for i in ids]
        groups = [accounts[i] for i in ids]
        selected = {arm: [[h[i] for i in ids] for h in runs_] for arm, runs_ in predictions.items()}
        scores = {arm: [float(cer(refs, h)) for h in runs_] for arm, runs_ in selected.items()}
        gap = paired_gap(refs, selected['turkic'], selected['control'], groups, samples=2000, seed=0)
        return {
            'clips': len(ids), 'accounts': len(set(groups)), 'shared_accounts': len(set(groups) & known),
            'characters': sum(map(len, refs)), 'cer': scores,
            'mean': {k: float(np.mean(v)) for k, v in scores.items()},
            'control_minus_turkic': list(map(float, gap)),
        }

    full = summary(range(len(rows)))
    for arm in predictions:
        np.testing.assert_allclose(full['cer'][arm], saved['cer'][arm], rtol=0, atol=1e-10)
    subset = summary([i for i, account in enumerate(accounts) if account not in known])
    if (full['clips'], full['shared_accounts'], subset['clips'], subset['shared_accounts']) != (1602, 3, 1576, 0):
        raise ValueError('Unexpected pilot account overlap')
    print(json.dumps({'post_hoc': True, 'cluster': 'account', 'draws': 2000, 'seed': 0,
                      'all_retained': full, 'excluding_known_train_accounts': subset}, indent=2))


if __name__ == '__main__':
    main()
