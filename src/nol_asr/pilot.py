"""Run the six pilot trainings, then score Kyrgyz once.

    python -m nol_asr.pilot start    # picks a start that does not get stuck, writes start.json
    python -m nol_asr.pilot tune     # picks the learning rate on donor dev data, writes pilot.json
    python -m nol_asr.pilot check    # brings all six to step 3,000 and stops if any is stuck
    python -m nol_asr.pilot train    # finishes all six, resumes after an interruption
    python -m nol_asr.pilot score    # refuses to run until all six are finished
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from .check_data import ARMS, STORES, TESTS, problems
from .data import FeatureStore
from .model import Recognizer
from .scoring import cer, coarse, mismatched_cer, paired_gap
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


def score():
    folders = {arm: [RUNS / f"{arm}_{s}" for s in SEEDS] for arm in ARMS}
    waiting = [f.name for group in folders.values() for f in group if not (f / "done").exists()]
    if waiting:
        raise SystemExit(f"not finished: {', '.join(waiting)}")
    result = {"dev_cer": {f.name: last_dev(f) for group in folders.values() for f in group}}
    for test in TESTS:
        store = FeatureStore(STORES / test)
        refs, sentences = [i["phones"] for i in store.items], [i["text"] for i in store.items]
        outputs = {arm: [] for arm in ARMS}
        for arm, group in folders.items():
            for f in group:
                model = Recognizer().cuda()
                model.load_state_dict(torch.load(f / "checkpoint.pt", map_location="cuda", weights_only=True)["model"])
                outputs[arm].append(transcribe(model, store, "cuda"))
                (f / f"{test}.json").write_text(json.dumps(outputs[arm][-1], ensure_ascii=False, indent=0))
        report = {}
        for name, view in (("full", lambda x: x), ("coarse", lambda x: [coarse(t) for t in x])):
            runs = {arm: [view(o) for o in group] for arm, group in outputs.items()}
            each = {arm: [cer(view(refs), o) for o in group] for arm, group in runs.items()}
            report[name] = dict(
                cer={arm: np.round(v, 2).tolist() for arm, v in each.items()},
                mean={arm: round(float(np.mean(v)), 2) for arm, v in each.items()},
                seed_sd={arm: round(float(np.std(v, ddof=1)), 2) for arm, v in each.items()},
                mismatched={arm: round(float(np.mean([mismatched_cer(view(refs), o) for o in g])), 2) for arm, g in runs.items()},
                control_minus_turkic=[round(float(x), 2) for x in paired_gap(view(refs), runs["turkic"], runs["control"], sentences)],
            )
        result[test] = report
    (RUNS / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    {"start": start, "tune": tune, "check": lambda: run_all(CHECK_STEPS), "train": run_all, "score": score}[sys.argv[1]]()
