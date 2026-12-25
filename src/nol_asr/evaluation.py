"""Pilot analyses on fixed predictions. See PILOT.md for the decision rule."""

from statistics import fmean, stdev

from .scoring import cer, coarse, duration_control, edit_distance, mismatched_cer, paired_gap


def _summary(refs, runs, sentences):
    each = {a: [float(cer(refs, h)) for h in group] for a, group in runs.items()}
    gaps = [b - a for a, b in zip(each['turkic'], each['control'], strict=True)]
    interval = paired_gap(refs, runs['turkic'], runs['control'], sentences)
    return dict(cer=each, mean={a: fmean(v) for a, v in each.items()},
                seed_sd={a: stdev(v) for a, v in each.items()},
                mismatched={a: fmean(mismatched_cer(refs, h) for h in g) for a, g in runs.items()},
                control_minus_turkic=list(map(float, interval)), paired_gaps=gaps,
                leave_one_out=[fmean(gaps[:i] + gaps[i + 1:]) for i in range(len(gaps))])


def _permuted(refs, hyp, draws):
    errors = sum(edit_distance(refs[i], hyp[j]) for row in draws for i, j in enumerate(row))
    return 100 * errors / (len(draws) * sum(map(len, refs)))


def evaluate(refs, sentences, frames, outputs):
    draws, info = duration_control(frames, sentences)
    groups = [' '.join(s.casefold().split()) for s in sentences]

    def view(transform):
        runs = {a: [list(map(transform, h)) for h in group] for a, group in outputs.items()}
        return _summary(list(map(transform, refs)), runs, groups)

    full = _summary(refs, outputs, groups)
    full['duration_by_seed'] = {a: [_permuted(refs, h, draws) for h in g] for a, g in outputs.items()}
    full['duration_cer'] = {a: fmean(v) for a, v in full['duration_by_seed'].items()}
    sensitivity = {'without_spaces': view(lambda text: text.replace(' ', ''))}
    for source in 'qʁɯæŋ':
        target = coarse(source)
        table = str.maketrans(source, target)
        sensitivity[f'{source}_to_{target}'] = view(lambda text, table=table: text.translate(table))
    return dict(full=full, duration_control=info, coarse=view(coarse), sensitivity=sensitivity)


def decision(dev_means, full):
    learning = len(dev_means) == 6 and all(x <= 40 for x in dev_means)
    stable, signal = {}, {}
    for arm in ('turkic', 'control'):
        stable[arm] = full['seed_sd'][arm] <= 2
        beats_shift = full['mean'][arm] < full['mismatched'][arm]
        beats_duration = full['mean'][arm] < full['duration_cer'][arm]
        signal[arm] = 'unresolved' if beats_shift != beats_duration else ('pass' if beats_shift else 'fail')
    advance = learning and all(stable.values()) and all(s == 'pass' for s in signal.values())
    return dict(learning=learning, stable=stable, signal=signal, advance=advance)
