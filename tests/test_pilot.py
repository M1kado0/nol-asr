import json

from nol_asr import pilot


def test_training_gate_never_requires_target_stores(tmp_path, monkeypatch):
    from nol_asr.check_data import TESTS, problems

    monkeypatch.chdir(tmp_path)
    missing = problems()
    assert 'uz_train: missing' in missing
    assert all(f'{t}: missing' not in missing for t in TESTS)
    assert all(f'{t}: missing' in problems(include_tests=True) for t in TESTS)


def test_stale_final_dev_or_checkpoint_blocks_scoring(tmp_path, monkeypatch):
    import pytest
    import torch

    monkeypatch.chdir(tmp_path)
    folder = pilot.RUNS / 'turkic_1'
    folder.mkdir(parents=True)
    (folder / 'done').touch()
    settings = pilot.expected_settings('turkic', 1)
    (folder / 'settings.json').write_text(json.dumps(settings))
    record = dict(step=62000, dev_cer={'kaa_dev': 15, 'uz_dev': 16, 'tr_dev': 13})
    log = folder / 'log.jsonl'
    log.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='final dev'):
        pilot.final_model(folder, settings)
    log.write_text(json.dumps(dict(record, step=64000)))
    torch.save({'step': 62000}, folder / 'checkpoint.pt')
    with pytest.raises(ValueError, match='checkpoint step'):
        pilot.final_model(folder, settings)
    (folder / 'settings.json').write_text(json.dumps(dict(settings, seed=2)))
    with pytest.raises(ValueError, match='settings'):
        pilot.final_model(folder, settings)


def test_synthetic_pilot_filters_accounts_and_checks_digests(tmp_path, monkeypatch):
    import numpy as np
    import pytest
    import torch

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pilot, 'MODEL', dict(dim=8, layers=1, heads=1))
    languages = [lang for arm in pilot.ARMS.values() for lang in arm]
    for name in [f'{lang}_{split}' for lang in languages for split in ('train', 'dev')] + pilot.TESTS:
        folder = pilot.STORES / name
        folder.mkdir(parents=True)
        rows = [dict(frames=40, start=40 * i, text=c, phones=c, speaker=None) for i, c in enumerate('ab')]
        if name in ('tr_train', 'uz_dev'):
            rows[0]['speaker'] = 'shared'
        (folder / 'index.json').write_text(json.dumps(rows))
        np.zeros((80, 80), dtype=np.float16).tofile(folder / 'features.f16')
    pilot.freeze()
    with pytest.raises(SystemExit, match='not finished'):
        pilot.score(device='cpu')
    model = pilot.Recognizer(**pilot.MODEL)
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.zero_()
    for name, settings in pilot.manifest()['runs'].items():
        folder = pilot.RUNS / name
        folder.mkdir()
        (folder / 'done').touch()
        (folder / 'settings.json').write_text(json.dumps(settings))
        dev = {p.split('/')[-1]: 100 for p in settings['dev']}
        (folder / 'log.jsonl').write_text(json.dumps(dict(step=64000, dev_cer=dev)))
        torch.save(dict(step=64000, model=model.state_dict()), folder / 'checkpoint.pt')
    path = pilot.STORES / 'tr_train' / 'index.json'
    original = path.read_text()
    path.write_text(original + ' ')
    with pytest.raises(ValueError, match='donor files'):
        pilot.score(device='cpu')
    path.write_text(original)
    pilot.score(device='cpu')
    result = json.loads((pilot.RUNS / 'result.json').read_text())
    assert result['disjoint_dev']['turkic_1']['excluded_groups'] == {'uz_dev': 1, 'tr_dev': 0, 'kaa_dev': 0}
    assert not result['decision']['advance']
    for name in pilot.TESTS:
        assert result[name]['full']['mean']['turkic'] == 100
    with pytest.raises(SystemExit, match='already scored'):
        pilot.score(device='cpu')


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
