import io
import json

import numpy as np
import pytest
import soundfile
import torch

from nol_asr.data import Clip, FeatureStore
from nol_asr.train import Stuck, batches, padded, train


def make_store(folder, n=12):
    rng = np.random.default_rng(0)
    sounds = {}
    for i in range(n):
        b = io.BytesIO()
        soundfile.write(b, rng.normal(0, 0.1, 16000 + 800 * i), 16000, format="WAV")
        sounds[str(i)] = b.getvalue()
    groups = [[Clip(str(i), "s", f"t{i}", "qala", 1.0)] for i in range(n)]
    FeatureStore.write(folder, groups, sounds.__getitem__, "kk")
    return folder


def test_store_round_trip(tmp_path):
    store = FeatureStore(make_store(tmp_path / "s"))
    x, phones = store[3]
    assert len(store) == 12 and phones == "qala"
    assert x.shape == (store.items[3]["frames"], 80) and abs(x.mean()) < 0.01


def test_every_clip_appears_once_per_epoch_within_the_limit():
    lengths = [int(n) for n in np.random.default_rng(0).integers(100, 2000, 300)]
    groups = batches(lengths, 19200, seed=1, epoch=2)
    assert sorted(i for g in groups for i in g) == list(range(300))
    shapes = {(len(g), padded(max(lengths[i] for i in g))) for g in groups}
    assert max(n * t for n, t in shapes) <= 19200
    assert padded(200) == 200 and padded(201) == 400


def test_resumed_run_equals_uninterrupted_run(tmp_path):
    s = make_store(tmp_path / "s")
    size = dict(dim=32, layers=1, heads=2)
    options = dict(steps=6, seed=3, warmup=2, check=3, clean=2, middle=0.3, model_size=size, device="cpu")
    whole = train(tmp_path / "a", [s], [s], **options)
    train(tmp_path / "b", [s], [s], stop_at=3, **options)
    parts = train(tmp_path / "b", [s], [s], **options)
    for p, q in zip(whole.parameters(), parts.parameters()):
        assert torch.equal(p, q)


def test_stuck_run_stops_and_is_not_continued(tmp_path, monkeypatch):
    monkeypatch.setattr("nol_asr.train.STUCK_STEP", 2)
    monkeypatch.setattr("nol_asr.train.STUCK_CER", -1)
    s = make_store(tmp_path / "s")
    for _ in range(2):
        with pytest.raises(Stuck) as stop:
            train(tmp_path / "a", [s], [s], steps=6, seed=3, warmup=2, check=2,
                  model_size=dict(dim=32, layers=1, heads=2), device="cpu")
        assert stop.value.code == 3
    assert [json.loads(line)["step"] for line in open(tmp_path / "a" / "log.jsonl")] == [2]
