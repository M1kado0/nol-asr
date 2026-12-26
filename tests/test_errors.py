import pytest

from nol_asr.errors import missed, wer


def test_wer_is_pooled_over_words():
    assert wer(["a b c", "d"], ["a x c", "d e"]) == 50  # one substitution and one insertion in four words
    assert wer(["bul kitep"], ["bul kitep"]) == 0


@pytest.mark.parametrize("ref, hyp, want", [
    ("qala", "kala", [True, False, False, False]),
    ("su", "s", [False, True]),
    ("al", "aal", [False, False]),
    ("ab", "", [True, True]),
])
def test_missed_marks_replaced_and_dropped_symbols(ref, hyp, want):
    assert missed(ref, hyp) == want
    assert missed(ref, hyp, gaps_first=True) == want


def test_tied_alignments_can_blame_different_symbols():
    assert missed("aa", "a") == [True, False]
    assert missed("aa", "a", gaps_first=True) == [False, True]
