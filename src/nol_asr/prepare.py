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
from .data import Clip, CommonVoice, FeatureStore, Karakalpak, join_clips, select_clips

HOURS, DEV_HOURS, SPEAKER_HOURS, JOINED_SECONDS = 20.0, 0.5, 0.5, 16.0
STORES, HF = Path("data/stores"), Path("data/hf")


def _report(name, clips, groups, rejected, pool):
    hours = Counter()
    for c in clips:
        hours[c.speaker] += c.seconds / 3600
    seconds = sorted(sum(c.seconds for c in g) for g in groups)
    known = {k: v for k, v in hours.items() if k is not None}
    info = dict(
        store=name, clips=len(clips), hours=round(sum(hours.values()), 2), sentences=len({c.text for c in clips}),
        speakers=len(known) or None, top_speaker_hours=round(max(known.values()), 2) if known else None,
        utterances=len(groups), median_seconds=round(seconds[len(seconds) // 2], 1),
        phones_per_second=round(sum(len(c.phones) for c in clips) / sum(c.seconds for c in clips), 1),
        readable_pool=pool, rejected=rejected,
    )
    print(json.dumps(info), flush=True)
    (STORES / name / "report.json").write_text(json.dumps(info, indent=1))


def karakalpak():
    files = sorted((HF / "kaa/data").glob("*.parquet"))
    dev = Karakalpak([f for f in files if "validation" in f.name])
    train = Karakalpak([f for f in files if "train" in f.name])
    chosen_dev = select_clips(dev.clips(), DEV_HOURS, SPEAKER_HOURS, 0)
    held_out = {c.text for c in dev.clips()}
    chosen = select_clips(train.clips(), HOURS, SPEAKER_HOURS, 0, banned=held_out)
    for name, corpus, clips in (("kaa_dev", dev, chosen_dev), ("kaa_train", train, chosen)):
        groups = [[c] for c in corpus.in_file_order(clips)]
        FeatureStore.write(STORES / name, groups, corpus.audio, "kaa")
        _report(name, clips, groups, len(corpus.rejected), len(corpus.clips()))


def common_voice(lang):
    found = sorted(Path("data/raw").glob(f"*-{lang}.tar.gz")) + sorted(Path("data/raw").glob(f"*{lang}*.tar.gz"))
    if not found:
        raise SystemExit(f"no Common Voice archive for {lang} in data/raw")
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
        parts = {f"{lang}_dev": join_clips(dev, JOINED_SECONDS, 0), f"{lang}_train": join_clips(chosen, JOINED_SECONDS, 0)}
    audio = corpus.extract([c.id for p in parts.values() for g in p for c in g], f"data/clips/{lang}")
    for name, groups in parts.items():
        FeatureStore.write(STORES / name, groups, audio, lang)
        _report(name, [c for g in groups for c in g], groups, len(corpus.rejected), len(corpus.tables["validated"]))


def fleurs_kyrgyz():
    folder = HF / "fleurs/data/ky_kg"
    rows = [r for r in csv.reader(open(folder / "test.tsv", encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE)]
    clips, dropped = [], 0
    for r in rows:
        try:
            clips.append(Clip(r[1], None, r[2], to_phones(r[2], "ky"), int(r[5]) / 16000))
        except UnsupportedText:
            dropped += 1
    with tarfile.open(folder / "audio/test.tar.gz") as tar:
        sounds = {Path(m.name).name: tar.extractfile(m).read() for m in tar if m.isfile()}
    groups = [[c] for c in clips]
    FeatureStore.write(STORES / "ky_fleurs_test", groups, sounds.__getitem__, "ky")
    _report("ky_fleurs_test", clips, groups, dropped, len(rows))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        {"kaa": karakalpak, "ky_fleurs": fleurs_kyrgyz}.get(name, lambda: common_voice(name))()
