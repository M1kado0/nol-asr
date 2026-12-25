import torch

from nol_asr.model import BLANK, SYMBOL_LIST, Recognizer, collapse, encode


def test_text_round_trip():
    ids = encode("qɯz kyn")
    frames = [i for x in ids for i in (x, x, BLANK)]
    assert collapse(frames) == "qɯz kyn"
    assert len(set(SYMBOL_LIST)) == len(SYMBOL_LIST) == 38


def test_padding_does_not_change_the_output():
    torch.manual_seed(0)
    model = Recognizer(dim=32, layers=2, heads=2).eval()
    x = torch.randn(1, 200, 80)
    padded = torch.cat([x, torch.zeros(1, 80, 80)], 1)
    with torch.no_grad():
        a, la = model(x, torch.tensor([200]))
        b, lb = model(padded, torch.tensor([200]))
    n = int(la[0])
    assert n == int(lb[0]) == 50
    assert torch.allclose(a[0, :n], b[0, :n], atol=1e-4)


def test_garbage_in_the_padding_is_invisible():
    torch.manual_seed(0)
    model = Recognizer(dim=32, layers=2, heads=2).eval()
    x = torch.randn(1, 200, 80)
    clean, dirty = (torch.cat([x, fill], 1) for fill in (torch.zeros(1, 80, 80), torch.randn(1, 80, 80) * 9))
    with torch.no_grad():
        a, n = model(clean, torch.tensor([200]))
        b, _ = model(dirty, torch.tensor([200]))
    # Only the last frame touches the padding, through the subsampling kernel.
    assert torch.allclose(a[0, : n[0] - 1], b[0, : n[0] - 1], atol=1e-4)


def test_small_branches_let_the_audio_through_at_the_start():
    share = {}
    for branch in (1.0, 0.1):
        torch.manual_seed(0)
        model, seen = Recognizer(branch=branch).eval(), []
        model.blocks[-1].register_forward_hook(lambda block, x, y: seen.append(y[0]))
        with torch.no_grad():
            model(torch.randn(1, 400, 80), torch.tensor([400]))
        share[branch] = (seen[0].var(0).mean() / seen[0].pow(2).mean()).item()
    assert share[0.1] > 5 * share[1.0], share
