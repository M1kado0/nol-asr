import pytest

from nol_asr.scoring import cer, coarse, edit_distance, paired_gap


def test_duration_control_rejects_length_only_signal():
    from nol_asr.scoring import duration_control, mismatched_cer

    refs = ['a', 'b', 'ababa', 'babab']
    hyps = ['a' * len(r) for r in refs]
    assert cer(refs, hyps) < mismatched_cer(refs, hyps)
    draws, info = duration_control([100, 100, 500, 500], refs)
    assert len(draws) == 100 and info['coverage'] == 1
    assert all(cer(refs, [hyps[i] for i in row]) == 50 for row in draws)


def test_repeated_readings_force_bin_widening():
    from nol_asr.scoring import duration_control

    sentences = [' A', 'a', 'b', 'c']
    draws, info = duration_control([100, 100, 200, 200], sentences)
    assert info['max_seconds'] == 1
    for row in draws:
        assert sorted(row) == list(range(4))
        assert set(row[:2]) == {2, 3}
    with pytest.raises(ValueError, match='no complete'):
        duration_control([1, 2, 3], ['a', 'A', 'b'])


def test_decision_uses_unrounded_limits_and_both_controls():
    from nol_asr.evaluation import decision, evaluate

    refs = ['a', 'b', 'ababa', 'babab']
    length_only = ['a' * len(r) for r in refs]
    report = evaluate(refs, refs, [100, 100, 500, 500],
                      {'turkic': [length_only] * 3, 'control': [refs] * 3})
    assert report['full']['paired_gaps'] == [-50] * 3
    assert report['full']['leave_one_out'] == [-50] * 3
    assert report['full']['duration_cer']['turkic'] == 50
    assert len(report['sensitivity']) == 6
    full = report['full']
    assert decision([40] * 6, full)['signal']['turkic'] == 'unresolved'
    full['duration_cer']['turkic'] = 51
    full['seed_sd']['control'] = 2
    assert decision([40] * 6, full)['advance']
    assert not decision([40.0001] * 6, full)['advance']
    full['seed_sd']['control'] = 2.0001
    assert not decision([40] * 6, full)['advance']


def test_edit_distance():
    assert edit_distance("qala", "kala") == 1
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "abc") == 0


def test_cer_is_pooled_over_the_corpus():
    # 1 error over 5 reference symbols, not the mean of per-clip rates.
    assert cer(["a", "bbbb"], ["c", "bbbb"]) == pytest.approx(20.0)


def test_coarse_merges_the_agreed_pairs():
    assert coarse("qɯz ʁæŋ") == "kiz ɡan"


def test_paired_gap_sign_and_interval():
    refs = ["abcd"] * 40
    good, bad = ["abcd"] * 40, ["abxx"] * 40
    gap, low, high = paired_gap(refs, [good], [bad], groups=list(range(40)), samples=200)
    assert gap == low == high == pytest.approx(50.0)


def test_interval_resamples_sentences_not_clips():
    # Two readings of one sentence are one group, so there is nothing to resample.
    refs = ["abcd", "abcd"]
    gap, low, high = paired_gap(refs, [["abcd", "abcd"]], [["abcd", "xxxx"]], groups=[7, 7], samples=100)
    assert low == high == gap
