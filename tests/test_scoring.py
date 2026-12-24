import pytest

from nol_asr.scoring import cer, coarse, edit_distance, paired_gap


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
