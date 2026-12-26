import io
import tarfile
from pathlib import Path

import pytest

from nol_asr.data import Clip, CommonVoice, join_clips, select_clips


def clips(n, speaker, seconds=4.0, start=0):
    return [Clip(f"{speaker}{i}", speaker, f"text {speaker} {i + start}", "ab", seconds) for i in range(n)]


def test_speaker_cap_and_target_hours():
    pool = clips(2000, "a") + clips(2000, "b") + clips(2000, "c")
    chosen = select_clips(pool, hours=1.0, speaker_hours=0.5, seed=0)
    by = {s: sum(c.seconds for c in chosen if c.speaker == s) / 3600 for s in "abc"}
    assert max(by.values()) <= 0.5
    assert 0.99 <= sum(by.values()) <= 1.0


def test_each_sentence_is_used_once():
    pool = [Clip(str(i), f"s{i}", "same text", "ab", 4.0) for i in range(50)]
    assert len(select_clips(pool, hours=1, speaker_hours=0.5, seed=0)) == 1


def test_selection_is_reproducible_and_seeded():
    pool = clips(500, "a") + clips(500, "b")
    first = select_clips(pool, 0.2, 0.5, seed=1)
    assert first == select_clips(list(reversed(pool)), 0.2, 0.5, seed=1)
    assert first != select_clips(pool, 0.2, 0.5, seed=2)


def test_banned_sentences_are_left_out():
    pool = clips(10, "a")
    assert all(c.text not in {"text a 3"} for c in select_clips(pool, 1, 1, 0, banned={"text a 3"}))


def test_joining_keeps_speaker_order_and_length():
    groups = join_clips(clips(10, "a") + clips(3, "b"), target=16.0, seed=0)
    assert sorted(c.id for g in groups for c in g) == sorted(c.id for c in clips(10, "a") + clips(3, "b"))
    for g in groups:
        assert len({c.speaker for c in g}) == 1
        assert sum(c.seconds for c in g) <= 20.0


def test_clips_without_a_speaker_are_never_joined():
    pool = [Clip(str(i), None, f"t{i}", "ab", 5.0) for i in range(4)]
    assert all(len(g) == 1 for g in join_clips(pool, target=16.0, seed=0))
    assert len(select_clips(pool, 1, 0.001, 0)) == 4


def test_interrupted_extraction_never_leaves_a_short_clip(tmp_path, monkeypatch):
    archive, sound = tmp_path / "cv-ky.tar.gz", b"x" * 1000
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo("clips/a.mp3")
        member.size = len(sound)
        tar.addfile(member, io.BytesIO(sound))
    corpus, write = CommonVoice(archive, "ky"), Path.write_bytes

    def cut(path, data):
        write(path, data[:10])
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(Path, "write_bytes", cut)
        with pytest.raises(KeyboardInterrupt):
            corpus.extract(["a.mp3"], tmp_path / "clips")
    assert corpus.extract(["a.mp3"], tmp_path / "clips")("a.mp3") == sound
