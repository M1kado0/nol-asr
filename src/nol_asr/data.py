"""Clip selection, joining and feature storage."""

import csv
import io
import json
import re
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile
import torch
import torchaudio

from .alphabet import UnsupportedText, to_phones

RATE = 16000
FRAMES_PER_SECOND = 100


@dataclass(frozen=True)
class Clip:
    id: str
    speaker: str | None
    text: str
    phones: str
    seconds: float


def select_clips(pool, hours, speaker_hours, seed, banned=frozenset()):
    """Random clips up to `hours`, one per sentence, at most `speaker_hours` per known speaker."""
    pool = sorted(pool, key=lambda c: c.id)
    order = np.random.default_rng(seed).permutation(len(pool))
    chosen, texts, used, total = [], set(banned), defaultdict(float), 0.0
    for i in order:
        c = pool[i]
        if c.text in texts or total + c.seconds > hours * 3600:
            continue
        if c.speaker is not None and used[c.speaker] + c.seconds > speaker_hours * 3600:
            continue
        chosen.append(c)
        texts.add(c.text)
        used[c.speaker] += c.seconds
        total += c.seconds
    return chosen


def join_clips(clips, target, seed, longest=20.0):
    """Group clips of one speaker until each group lasts about `target` seconds."""
    rng = np.random.default_rng(seed)
    by_speaker, groups = defaultdict(list), []
    for c in clips:
        if c.speaker is None:
            groups.append([c])
        else:
            by_speaker[c.speaker].append(c)
    for speaker in sorted(by_speaker):
        own = by_speaker[speaker]
        group, length = [], 0.0
        for i in rng.permutation(len(own)):
            c = own[i]
            if group and (length >= target or length + c.seconds > longest):
                groups.append(group)
                group, length = [], 0.0
            group.append(c)
            length += c.seconds
        groups.append(group)
    return groups


# --- Audio -----------------------------------------------------------------

_mel = torchaudio.transforms.MelSpectrogram(RATE, n_fft=400, hop_length=160, n_mels=80)


def features(audio_bytes):
    """Log-mel features, normalized per clip and band. Returns float16 [frames, 80]."""
    wave, rate = soundfile.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    wave = torch.from_numpy(wave.mean(1))
    if rate != RATE:
        wave = torchaudio.functional.resample(wave, rate, RATE)
    x = (_mel(wave) + 1e-6).log().T
    x = (x - x.mean(0)) / (x.std(0) + 1e-3)
    return x.numpy().astype(np.float16)


class FeatureStore:
    """All utterances of one split in a single memory-mapped array."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.items = json.loads((self.folder / "index.json").read_text())
        frames = sum(i["frames"] for i in self.items)
        self.array = np.memmap(self.folder / "features.f16", np.float16, "r", shape=(frames, 80))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, n):
        i = self.items[n]
        return np.array(self.array[i["start"] : i["start"] + i["frames"]]), i["phones"]

    @staticmethod
    def write(folder, groups, audio, lang):
        """Write joined groups. `audio` maps a clip id to its encoded bytes."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        items, start = [], 0
        with open(folder / "features.f16", "wb") as out:
            for group in groups:
                x = np.concatenate([features(audio(c.id)) for c in group])
                phones = " ".join(c.phones for c in group)
                x.tofile(out)
                items.append(
                    {"start": start, "frames": len(x), "phones": phones, "lang": lang,
                     "speaker": group[0].speaker, "clips": [c.id for c in group],
                     "text": " ".join(c.text for c in group)}
                )
                start += len(x)
        (folder / "index.json").write_text(json.dumps(items, ensure_ascii=False))
        return start / FRAMES_PER_SECOND / 3600


# --- Corpora ---------------------------------------------------------------


def _clip(rejected, id, speaker, text, seconds, lang):
    try:
        phones = to_phones(text, lang)
    except UnsupportedText:
        rejected['unsupported'] += 1
        return None
    # CTC needs at least one 40 ms frame per symbol. Odd rates are usually bad transcripts.
    if not 1.0 <= seconds <= 28.0:
        rejected['duration'] += 1
        return None
    if not 3 <= len(phones) / seconds <= 24:
        rejected['rate'] += 1
        return None
    return Clip(id, speaker, " ".join(text.split()), phones, seconds)


def member_bytes(tar, member):
    if not member.isfile():
        raise ValueError('expected a regular archive member')
    stream = tar.extractfile(member)
    if stream is None:
        raise ValueError('missing archive member')
    with stream:
        return stream.read()


class CommonVoice:
    """Reads a Common Voice archive without unpacking all of it."""

    def __init__(self, archive, lang):
        self.archive, self.lang, self.rejected = Path(archive), lang, {}
        self.tables, self.seconds = {}, {}
        with tarfile.open(archive, "r|*") as tar:
            for m in tar:
                name = Path(m.name).name
                if re.fullmatch(r"(validated|train|dev|test|clip_durations)\.tsv", name):
                    text = member_bytes(tar, m).decode("utf8")
                    rows = list(csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE))
                    if name == "clip_durations.tsv":
                        self.seconds = {r["clip"]: float(r["duration[ms]"]) / 1000 for r in rows}
                    else:
                        self.tables[name[:-4]] = rows

    def clips(self, table):
        self.rejected[table] = Counter()
        made = (
            _clip(self.rejected[table], r["path"], r["client_id"], r["sentence"], self.seconds.get(r["path"], 0), self.lang)
            for r in self.tables[table]
        )
        return [c for c in made if c]

    def extract(self, ids, folder):
        """One pass over the archive, saving only the wanted clips."""
        folder, wanted = Path(folder), set(ids)
        folder.mkdir(parents=True, exist_ok=True)
        wanted -= {p.name for p in folder.iterdir()}
        if wanted:
            with tarfile.open(self.archive, "r|*") as tar:
                for m in tar:
                    name = Path(m.name).name
                    if name in wanted:
                        part = folder / f"{name}.part"  # An interrupted write must not look like a finished clip.
                        part.write_bytes(member_bytes(tar, m))
                        part.replace(folder / name)
                        wanted.discard(name)
        if wanted:
            raise FileNotFoundError(f"{len(wanted)} clips missing from {self.archive}")
        return lambda id: (folder / id).read_bytes()


class Karakalpak:
    """Reads Karakalpak parquet files. The corpus has no speaker ids."""

    def __init__(self, files):
        import pyarrow.parquet as pq

        self.rejected, self._where, self._pq = Counter(), {}, pq
        self.files, self._cache = list(files), (None, None)
        self._clips = []
        for f in self.files:
            table = pq.ParquetFile(f)
            for g in range(table.num_row_groups):
                for row, r in enumerate(table.read_row_group(g).to_pylist()):
                    id = f"{Path(f).name}:{r['id']}"  # ids restart in every split
                    seconds = soundfile.info(io.BytesIO(r["audio"]["bytes"])).duration
                    c = _clip(self.rejected, id, None, r["text"], seconds, "kaa")
                    if c:
                        self._where[id] = (f, g, row)
                        self._clips.append(c)

    def clips(self):
        return self._clips

    def audio(self, id):
        f, g, row = self._where[id]
        key, column = self._cache
        if key != (f, g) or column is None:
            column = self._pq.ParquetFile(f).read_row_group(g, columns=["audio"]).column("audio")
            self._cache = ((f, g), column)
        return column[row].as_py()["bytes"]

    def in_file_order(self, clips):
        return sorted(clips, key=lambda c: tuple(map(str, self._where[c.id][:1])) + self._where[c.id][1:])
