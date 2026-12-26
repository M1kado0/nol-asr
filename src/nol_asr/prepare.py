"""Build feature stores for the pilot. Selection uses seed 0 for every model.

    python -m nol_asr.prepare kaa|uz|tr|ka|hu|cy|ky
"""

import csv
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path

from .alphabet import UnsupportedText, to_phones
from .data import (
    Clip,
    CommonVoice,
    FeatureStore,
    Karakalpak,
    join_clips,
    member_bytes,
    select_clips,
)

HOURS, DEV_HOURS, SPEAKER_HOURS, JOINED_SECONDS = 20.0, 0.5, 0.5, 16.0
STORES, HF = Path("data/stores"), Path("data/hf")


def _report(name, clips, groups, reasons, source_clips, shared=None):
    hours = Counter()
    for c in clips:
        hours[c.speaker] += c.seconds / 3600
    seconds = sorted(sum(c.seconds for c in g) for g in groups)
    known = {k: v for k, v in hours.items() if k is not None}
    info = {
        'store': name, 'clips': len(clips), 'hours': round(sum(hours.values()), 2),
        'sentences': len({c.text for c in clips}), 'speakers': len(known) or None,
        'top_speaker_hours': round(max(known.values()), 2) if known else None,
        'utterances': len(groups), 'median_seconds': round(seconds[len(seconds) // 2], 1),
        'phones_per_second': round(sum(len(c.phones) for c in clips) / sum(c.seconds for c in clips), 1),
        'source_clips': source_clips, 'readable_pool': source_clips - reasons.total(),
        'rejected': reasons.total(), 'reasons': reasons,
    }
    if shared is not None:
        info['shared_dev_phone_sequences_before_join'] = shared
    print(json.dumps(info), flush=True)
    (STORES / name / "report.json").write_text(json.dumps(info, indent=1))


def _shared(train, dev):
    # Report collisions without changing the frozen selection.
    return len({c.phones for c in train} & {c.phones for c in dev})


def karakalpak():
    files = sorted((HF / "kaa/data").glob("*.parquet"))
    expected = {'train-00000-of-00008.parquet', 'train-00001-of-00008.parquet',
                'validation-00000-of-00001.parquet'}
    if {f.name for f in files} != expected:
        raise SystemExit('expected only the three pilot shards from scripts/download_public.py')
    dev = Karakalpak([f for f in files if "validation" in f.name])
    train = Karakalpak([f for f in files if "train" in f.name])
    chosen_dev = select_clips(dev.clips(), DEV_HOURS, SPEAKER_HOURS, 0)
    held_out = {c.text for c in dev.clips()}
    chosen = select_clips(train.clips(), HOURS, SPEAKER_HOURS, 0, banned=held_out)
    for name, corpus, clips in (("kaa_dev", dev, chosen_dev), ("kaa_train", train, chosen)):
        groups = [[c] for c in corpus.in_file_order(clips)]
        FeatureStore.write(STORES / name, groups, corpus.audio, "kaa")
        _report(name, clips, groups, corpus.rejected, len(corpus.clips()) + corpus.rejected.total(),
                _shared(chosen, chosen_dev) if corpus is train else None)


def common_voice(lang):
    if lang not in {'ky', 'tr', 'uz', 'ka', 'hu', 'cy'}:
        raise SystemExit(f'unknown pilot language: {lang}')
    found = list(Path('data/raw').glob(f'*-{lang}.tar.gz'))
    if len(found) != 1:
        raise SystemExit(f'expected exactly one *-{lang}.tar.gz in data/raw, found {len(found)}')
    shared = None
    corpus = CommonVoice(found[0], lang)
    if lang == "ky":
        parts = {"ky_cv_test": [[c] for c in corpus.clips("test")]}
    else:
        dev = select_clips(corpus.clips("dev"), DEV_HOURS, SPEAKER_HOURS / 5, 0)
        # The official dev and test splits hold most speakers, and we do not use the rest of
        # them. Excluding only our own dev speakers keeps training at 20 h and ~1,000 voices.
        speakers, texts = {c.speaker for c in dev}, {c.text for c in dev}
        pool = [c for c in corpus.clips("validated") if c.speaker not in speakers]
        chosen = select_clips(pool, HOURS, SPEAKER_HOURS, 0, banned=texts)
        shared = _shared(chosen, dev)
        parts = {f"{lang}_dev": join_clips(dev, JOINED_SECONDS, 0), f"{lang}_train": join_clips(chosen, JOINED_SECONDS, 0)}
    audio = corpus.extract([c.id for p in parts.values() for g in p for c in g], f"data/clips/{lang}")
    for name, groups in parts.items():
        FeatureStore.write(STORES / name, groups, audio, lang)
        split = {'train': 'validated', 'dev': 'dev', 'test': 'test'}[name.split('_')[-1]]
        _report(name, [c for g in groups for c in g], groups, corpus.rejected[split], len(corpus.tables[split]),
                shared if split == 'validated' else None)


def fleurs_kyrgyz():
    folder = HF / "fleurs/data/ky_kg"
    with (folder / 'test.tsv').open(encoding='utf8') as source:
        rows = list(csv.reader(source, delimiter='\t', quoting=csv.QUOTE_NONE))
    clips, dropped = [], 0
    for r in rows:
        try:
            clips.append(Clip(r[1], None, r[2], to_phones(r[2], "ky"), int(r[5]) / 16000))
        except UnsupportedText:
            dropped += 1
    with tarfile.open(folder / "audio/test.tar.gz") as tar:
        sounds = {Path(m.name).name: member_bytes(tar, m) for m in tar if m.isfile()}
    groups = [[c] for c in clips]
    FeatureStore.write(STORES / "ky_fleurs_test", groups, sounds.__getitem__, "ky")
    _report("ky_fleurs_test", clips, groups, Counter(unsupported=dropped), len(rows))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name == 'kaa':
            karakalpak()
        elif name == 'ky_fleurs':
            fleurs_kyrgyz()
        else:
            common_voice(name)
