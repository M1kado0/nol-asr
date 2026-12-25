import json

from nol_asr import pilot


def test_all_six_are_checked_before_any_is_finished(tmp_path, monkeypatch):
    calls, size = [], {"branch": 0.1}

    def fake_train(folder, train_stores, dev_stores, seed, stop_at, **settings):
        folder.mkdir(parents=True, exist_ok=True)
        calls.append((folder.name, stop_at, settings["model_size"]))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pilot, "train", fake_train)
    monkeypatch.setattr(pilot, "problems", lambda: [])
    pilot.SETTINGS.write_text(json.dumps(dict(steps=10, model_size=size)))
    names = [f"{arm}_{seed}" for seed in pilot.SEEDS for arm in pilot.ARMS]

    pilot.run_all(pilot.CHECK_STEPS)
    assert not list(tmp_path.glob("runs/pilot/*/done"))
    pilot.run_all()
    assert calls == [(n, 3000, size) for n in names] + [(n, None, size) for n in names]
    assert len(list(tmp_path.glob("runs/pilot/*/done"))) == 6
