"""Gate before the pilot: fails if stores leak, are uneven or hold broken audio.

    python -m nol_asr.check_data                  # donors only
    python -m nol_asr.check_data --include-tests  # separate integrity check
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .alphabet import SYMBOLS, to_phones
from .data import FeatureStore

STORES = Path("data/stores")
ARMS = {"turkic": ["kaa", "uz", "tr"], "control": ["ka", "hu", "cy"]}
TESTS = ["ky_fleurs_test", "ky_cv_test"]


def hours(store):
    return sum(i["frames"] for i in store.items) / 360000


def problems(include_tests=False):
    found, stores = [], {}
    targets = TESTS if include_tests else []

    def need(ok, message):
        if not ok:
            found.append(message)

    langs = [lang for arm in ARMS.values() for lang in arm]
    for name in [f"{lang}_{part}" for lang in langs for part in ("train", "dev")] + targets:
        if not (STORES / name / "index.json").exists():
            found.append(f"{name}: missing")
            continue
        s = stores[name] = FeatureStore(STORES / name)
        need(all(to_phones(i["text"], i["lang"]) == i["phones"] for i in s.items), f"{name}: labels are out of date")
        need(all(set(i["phones"]) <= SYMBOLS | {" "} for i in s.items), f"{name}: unknown symbols")
        need(all(len(i["phones"]) < i["frames"] / 4 for i in s.items), f"{name}: text too long for CTC")
        flat = [n for n in range(len(s)) if not 0.5 < s[n][0].astype(np.float32).std() < 2]
        need(not flat, f"{name}: {len(flat)} silent or broken utterances")
        clips = [c for i in s.items for c in i["clips"]]
        need(len(clips) == len(set(clips)), f"{name}: repeated clips")

    for lang in langs:
        if f"{lang}_train" not in stores or f"{lang}_dev" not in stores:
            continue
        train, dev = stores[f"{lang}_train"].items, stores[f"{lang}_dev"].items
        need(19 <= hours(stores[f"{lang}_train"]) <= 20.5, f"{lang}: {hours(stores[f'{lang}_train']):.1f} training hours")
        need(not {c for i in train for c in i["clips"]} & {c for i in dev for c in i["clips"]}, f"{lang}: shared clips")
        need(not {i["text"] for i in train} & {i["text"] for i in dev}, f"{lang}: shared texts")
        need(not {i["speaker"] for i in train} & {i["speaker"] for i in dev} - {None}, f"{lang}: shared speakers")

    if not include_tests:
        return found

    tests = {i["phones"] for t in targets if t in stores for i in stores[t].items}
    for name, s in stores.items():
        if name not in TESTS:
            need(not tests & {i["phones"] for i in s.items}, f"{name}: contains a Kyrgyz test sentence")

    if not found:
        for arm, members in ARMS.items():
            sounds = Counter(c for lang in members for i in stores[f"{lang}_train"].items for c in i["phones"])
            total = sum(hours(stores[f"{lang}_train"]) for lang in members)
            target = Counter(c for i in stores["ky_fleurs_test"].items for c in i["phones"])
            unheard = {c: round(100 * n / target.total(), 1) for c, n in target.items() if sounds[c] < 500}
            print(json.dumps(dict(arm=arm, hours=round(total, 1), rare_target_sounds_percent=unheard), ensure_ascii=False))
    return found


if __name__ == "__main__":
    found = problems(include_tests='--include-tests' in sys.argv[1:])
    print("\n".join(found) or "data check passed")
    sys.exit(bool(found))
