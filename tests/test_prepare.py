import io
import json
import tarfile

import numpy as np
import pytest
import soundfile

from nol_asr.prepare import common_voice, karakalpak


def archive(tmp_path, lang, tables):
    folder = tmp_path / 'data/raw'
    folder.mkdir(parents=True)
    wave = io.BytesIO()
    soundfile.write(wave, np.random.default_rng(0).normal(size=32000), 16000, format='WAV')
    files = {'clip_durations.tsv': b'clip\tduration[ms]\na.wav\t2000\nb.wav\t2000\nc.wav\t2000\n',
             'a.wav': wave.getvalue(), 'b.wav': wave.getvalue(), 'c.wav': wave.getvalue()}
    for split, rows in tables.items():
        files[split + '.tsv'] = ('path\tclient_id\tsentence\n' + rows).encode()
    with tarfile.open(folder / f'cv-{lang}.tar.gz', 'w:gz') as tar:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))


def test_cv_test_reports_its_own_denominator(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    archive(tmp_path, 'ky', {'test': 'a.wav\tA\tКыргыз тили\nb.wav\tB\t1\nc.wav\tC\tа\n',
                             'validated': 'a.wav\tA\tКыргыз тили\n'})
    common_voice('ky')
    report = json.loads((tmp_path / 'data/stores/ky_cv_test/report.json').read_text())
    assert report['source_clips'] == 3
    assert report['readable_pool'] == report['clips'] == 1
    assert report['rejected'] == 2
    assert report['reasons'] == {'unsupported': 1, 'rate': 1}


def test_report_overlap_before_joining_without_changing_pilot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    archive(tmp_path, 'tr', {'dev': 'a.wav\tA\tMerhaba!\nd.wav\tD\t123\n',
                             'validated': 'b.wav\tB\tmerhaba\nc.wav\tB\tbir elma\n'})
    common_voice('tr')
    report = json.loads((tmp_path / 'data/stores/tr_train/report.json').read_text())
    assert report['rejected'] == 0
    assert report['clips'] == 2 and report['utterances'] == 1
    assert report['shared_dev_phone_sequences_before_join'] == 1


def test_ambiguous_inputs_stop_before_decoding(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / 'data/raw'
    folder.mkdir(parents=True)
    for name in ('old-ky.tar.gz', 'new-ky.tar.gz'):
        (folder / name).touch()
    with pytest.raises(SystemExit, match='exactly one'):
        common_voice('ky')
    folder = tmp_path / 'data/hf/kaa/data'
    folder.mkdir(parents=True)
    (folder / 'extra.parquet').touch()
    with pytest.raises(SystemExit, match='shards'):
        karakalpak()
