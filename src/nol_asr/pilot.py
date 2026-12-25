"""Run the six pilot trainings, then score Kyrgyz once.

    python -m nol_asr.pilot freeze   # record local donor file digests and six run settings once
    python -m nol_asr.pilot start    # picks a start that does not get stuck, writes start.json
    python -m nol_asr.pilot tune     # picks the learning rate on donor dev data, writes pilot.json
    python -m nol_asr.pilot check    # brings all six to step 3,000 and stops if any is stuck
    python -m nol_asr.pilot train    # finishes all six, resumes after an interruption
    python -m nol_asr.pilot score    # refuses to run until all six are finished
"""

import hashlib
import json
import sys
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from .check_data import ARMS, STORES, TESTS, problems
from .data import FeatureStore
from .model import Recognizer
from .evaluation import decision, evaluate
from .scoring import cer
from .train import Stuck, train, transcribe

RUNS, SEEDS = Path("runs/pilot"), (1, 2, 3)
SETTINGS = Path("pilot.json")


STEPS, WARMUP, CHECK = 64000, 4000, 2000  # about 48 epochs of 60 h
PEAKS, TUNE_STEPS, TUNE_SEED = (2e-4, 4e-4), 8000, 100
# With augmentation from step 0 the Turkic arm got stuck at 73% CER while the control arm learned.
STARTS = {"clean": dict(clean=2000), "middle": dict(middle=0.3), "both": dict(clean=2000, middle=0.3)}
START_STEPS, START_FILE = 3000, Path("start.json")
# After tuning, Turkic seed 1 got stuck at 98% CER. Since then all six start with smaller blocks (see model.py)
# and must pass a check at step 3,000. The learning rate was not tuned again.
MODEL, CHECK_STEPS = dict(branch=0.1), 3000


def start():
    """Try the fixes on the arm that got stuck. Fixed rule: lowest mean dev CER, which must be below 65."""
    langs, means = ARMS["turkic"], {}
    for name, options in STARTS.items():
        folder = Path("runs/start") / name
        if not (folder / "done").exists():
            try:
                train(folder, [STORES / f"{x}_train" for x in langs], [STORES / f"{x}_dev" for x in langs], STEPS,
                      TUNE_SEED, PEAKS[0], WARMUP, 1000, stop_at=START_STEPS, **options)
            except Stuck:
                pass  # It stays in the comparison with its score.
            (folder / "done").touch()
        means[name] = float(np.mean(list(last_dev(folder).values())))
    print(means, flush=True)
    best = min(means, key=means.get)
    if means[best] >= 65:
        raise SystemExit("no start works; not continuing")
    START_FILE.write_text(json.dumps(STARTS[best]) + "\n")


def tune():
    """Same short runs for both arms. Fixed rule: lowest dev CER averaged over all six languages."""
    if found := problems():
        raise SystemExit("\n".join(found))
    options, means = json.loads(START_FILE.read_text()), {}
    for peak in PEAKS:
        scores = []
        for arm, langs in ARMS.items():
            folder = Path("runs/tune") / f"{arm}_{peak}"
            if not (folder / "done").exists():
                train(folder, [STORES / f"{x}_train" for x in langs], [STORES / f"{x}_dev" for x in langs], STEPS,
                      TUNE_SEED, peak, WARMUP, CHECK, stop_at=TUNE_STEPS, **options)
                (folder / "done").touch()
            scores += last_dev(folder).values()
        means[peak] = float(np.mean(scores))
    print(means, flush=True)
    best = min(means, key=means.get)
    SETTINGS.write_text(json.dumps(dict(steps=STEPS, peak=best, warmup=WARMUP, check=CHECK, **options,
                                        model_size=MODEL), indent=1) + "\n")


def run_all(stop_at=None):
    if found := problems():
        raise SystemExit("\n".join(found))
    settings = json.loads(SETTINGS.read_text())
    for seed in SEEDS:  # Both arms of a seed run back to back.
        for arm, langs in ARMS.items():
            folder = RUNS / f"{arm}_{seed}"
            if (folder / "done").exists():
                continue
            print(f"training {folder.name}", flush=True)
            train(folder, [STORES / f"{x}_train" for x in langs], [STORES / f"{x}_dev" for x in langs], seed=seed,
                  stop_at=stop_at, **settings)
            if stop_at is None:
                (folder / "done").touch()


def last_dev(folder):
    rows = [json.loads(line) for line in open(folder / "log.jsonl")]
    return [r["dev_cer"] for r in rows if "dev_cer" in r][-1]


def expected_settings(arm, seed):
    def paths(split):
        return [str(STORES / f'{lang}_{split}') for lang in ARMS[arm]]

    return dict(train=paths('train'), dev=paths('dev'), steps=STEPS, seed=seed,
                peak=0.0004, warmup=WARMUP, frames=19200, clean=2000, middle=0.0, model=MODEL)


def manifest():
    runs = {f'{a}_{s}': expected_settings(a, s) for a in ARMS for s in SEEDS}
    paths = {Path(p) for r in runs.values() for p in r['train'] + r['dev']}
    digests = {}
    for folder in sorted(paths):
        for name in ('index.json', 'features.f16'):
            path = folder / name
            with path.open('rb') as stream:
                digests[str(path)] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(runs=runs, sha256=digests)


def freeze():
    RUNS.mkdir(parents=True, exist_ok=True)
    data = manifest()
    with (RUNS / 'manifest.json').open('x') as stream:
        json.dump(data, stream, indent=1)


def final_model(folder, settings):
    if not (folder / 'done').is_file() or (folder / 'stuck').exists():
        raise ValueError(f'{folder}: incomplete run')
    if json.loads((folder / 'settings.json').read_text()) != settings:
        raise ValueError(f'{folder}: settings differ from frozen plan')
    last = json.loads((folder / 'log.jsonl').read_text().splitlines()[-1])
    dev = last.get('dev_cer', {})
    valid = all(isinstance(v, (int, float)) and np.isfinite(v) and v >= 0 for v in dev.values())
    if not valid or last.get('step') != STEPS or set(dev) != {Path(p).name for p in settings['dev']}:
        raise ValueError(f'{folder}: missing final dev record')
    state = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True)
    if state['step'] != STEPS:
        raise ValueError(f'{folder}: wrong checkpoint step')
    model = Recognizer(**settings['model'])
    model.load_state_dict(state['model'])
    return model


def donor_scores(model, settings, device):
    known = {i['speaker'] for p in settings['train'] for i in FeatureStore(p).items if i['speaker']}
    scores, filtered, excluded = {}, {}, {}
    for path in settings['dev']:
        store = FeatureStore(path)
        name = Path(path).name
        hyp = transcribe(model, store, device)
        refs = [i['phones'] for i in store.items]
        keep = [j for j, item in enumerate(store.items) if item['speaker'] not in known]
        scores[name] = float(cer(refs, hyp))
        excluded[name] = len(refs) - len(keep)
        filtered[name] = float(cer([refs[j] for j in keep], [hyp[j] for j in keep])) if keep else None
    return scores, dict(cer=filtered, excluded_groups=excluded)


def score(device='cuda'):
    names = [f'{a}_{s}' for a in ARMS for s in SEEDS]
    waiting = [n for n in names if not (RUNS / n / 'done').is_file()]
    if waiting:
        raise SystemExit(f"not finished: {', '.join(waiting)}")
    if (RUNS / 'result.json').exists():
        raise SystemExit('pilot already scored')
    frozen = json.loads((RUNS / 'manifest.json').read_text())
    if frozen != manifest():
        raise ValueError('donor files or run plan changed after freeze')
    models = {n: final_model(RUNS / n, frozen['runs'][n]) for n in names}
    result = dict(dev_cer={}, disjoint_dev={}, dev_mean={})
    for name, model in models.items():
        scores, filtered = donor_scores(model.to(device), frozen['runs'][name], device)
        model.cpu()
        result['dev_cer'][name] = scores
        result['disjoint_dev'][name] = filtered
        result['dev_mean'][name] = fmean(scores.values())

    for test in TESTS:
        store = FeatureStore(STORES / test)
        outputs = {a: [] for a in ARMS}
        for arm in ARMS:
            for seed in SEEDS:
                name = f'{arm}_{seed}'
                hyp = transcribe(models[name].to(device), store, device)
                models[name].cpu()
                outputs[arm].append(hyp)
                (RUNS / name / f'{test}.json').write_text(json.dumps(hyp, ensure_ascii=False, indent=0))
        result[test] = evaluate([i['phones'] for i in store.items], [i['text'] for i in store.items],
                                [i['frames'] for i in store.items], outputs)
    result['decision'] = decision(list(result['dev_mean'].values()), result['ky_fleurs_test']['full'])
    text = json.dumps(result, indent=1, allow_nan=False)
    pending = RUNS / 'result.json.tmp'
    pending.write_text(text)
    pending.replace(RUNS / 'result.json')
    print(text)


if __name__ == "__main__":
    {"freeze": freeze, "start": start, "tune": tune, "check": lambda: run_all(CHECK_STEPS),
     "train": run_all, "score": score}[sys.argv[1]]()
