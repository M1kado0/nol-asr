"""Render public SVGs from aggregate JSON. --check needs no private data."""
import argparse
import json
from pathlib import Path
from statistics import mean

ARMS = ('turkic', 'control')
COLORS = ('#006d67', '#a34519')
TESTS = ('ky_fleurs_test', 'ky_cv_test')


def load(name):
    return json.loads(Path('results', name + '.json').read_text())


def text(x, y, label, size=15):
    return f'<text x="{x}" y="{y}" font-size="{size}">{label}</text>'


def chart(title, items):
    return '\n'.join([
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 302" role="img">',
        f'<title>{title}</title>', '<rect width="800" height="302" fill="#fafaf7"/>',
        '<g font-family="Arial, sans-serif" fill="#162b36">', text(22, 32, title, 20),
        *[f'<circle cx="{554 + 112*i}" cy="26" r="6" fill="{COLORS[i]}"/>'
          + text(566 + 112*i, 31, arm.title()) for i, arm in enumerate(ARMS)],
        *items, '</g></svg>', ''])


def bars(title, pairs, maximum):
    items = []
    for tick in range(0, maximum + 1, maximum // 5):
        x = 166 + 550 * tick // maximum
        items += [f'<path d="M{x} 58v195" stroke="#d1d9db"/>', text(x - 6, 279, f'{tick}%')]
    for i, (label, scores) in enumerate(pairs):
        items.append(text(22, 111 + i * 96, label, 16))
        for j, arm in enumerate(ARMS):
            value = scores[arm]
            w, y = round(550 * value / maximum, 2), 73 + 96 * i + 36 * j
            items += [f'<rect x="166" y="{y}" width="{w}" height="28" fill="{COLORS[j]}"/>',
                      text(174 + w, y + 20, f'{value:.2f}%')]
    return chart(title, items)


def curves():
    dev = load('dev')
    items = []
    for tick in range(0, 51, 10):
        y = 255 - tick * 4
        items += [text(14, y + 5, f'{tick}%'), f'<path d="M60 {y}h704" stroke="#d1d9db"/>']
    for step in range(0, 65, 16):
        items.append(text(51 + step * 11, 280, f'{step}k'))
    for j, arm in enumerate(ARMS):
        for seed in (1, 2, 3):
            points = ' '.join(f'{60 + x * .011:.1f},{255 - y * 4:.2f}' for x, y in dev[f'{arm}_{seed}'])
            items.append(f'<polyline points="{points}" fill="none" stroke="{COLORS[j]}" stroke-width="2"/>')
    return chart('Donor dev CER by training step (different languages)', items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    check = parser.parse_args().check
    full = [load('pilot')[test]['full'] for test in TESTS]
    charts = {
        'transfer_results': bars('Kyrgyz shared-alphabet CER (lower is better)',
                                 [('FLEURS', full[0]['mean']), ('Common Voice', full[1]['mean'])], 60),
        'mismatch_controls': bars('FLEURS CER with reassigned predictions',
                                  [('Half-shift', full[0]['mismatched']), ('Duration match', full[0]['duration_cer'])], 100),
        'training_curves': curves(),
    }
    for name, svg in charts.items():
        path = Path('figures', name + '.svg')
        if check:
            if svg != path.read_text():
                raise SystemExit(f'Stale chart: {path}')
        else:
            path.write_text(svg)
    readme = Path('README.md').read_text()
    for label, test in zip(('FLEURS', 'Common Voice'), full, strict=True):
        scores = [mean(test['cer'][arm]) for arm in ARMS]
        gap, low, high = test['control_minus_turkic']
        row = f'| {label} | {scores[0]:.2f}% | {scores[1]:.2f}% | {gap:.2f} | {low:.2f} to {high:.2f} |'
        if row not in readme or abs(scores[1] - scores[0] - gap) > 1e-9:
            raise SystemExit(f'Check README row: {label}')
    fleurs = load('diagnostics')['tests']['ky_fleurs_test']
    parts = fleurs['gap_by_symbol_support']
    rare, similar = parts['more_turkic'], parts['comparable']['missed_percent']
    low, high = load('cv_accounts')['all_retained']['control_minus_turkic'][1:]
    for fact in (
        f"{fleurs['mean_wer']['turkic']:.1f}% for Turkic and {fleurs['mean_wer']['control']:.1f}% for control",
        (f"{rare['percent_of_references']:.1f}% of FLEURS reference characters and account for "
         f"{rare['gap_points']:.1f} of the {full[0]['control_minus_turkic'][0]:.1f} points"),
        f"({similar['turkic']:.1f}% against {similar['control']:.1f}%)",
        f'{low:.2f} to {high:.2f}.',
    ):
        if fact not in readme:
            raise SystemExit(f'Check README: {fact}')


if __name__ == '__main__':
    main()
