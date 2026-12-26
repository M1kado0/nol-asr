# Nol-ASR: zero hours of Kazakh

**Kyrgyz pilot.** Can a speech recognizer trained from scratch on other languages transcribe a language it never trained on? The pilot tests this on Kyrgyz. The planned Kazakh study has no results yet.

Six Conformer-CTC models trained on approximately 60 hours each. The Turkic mixture made fewer errors on both retained Kyrgyz subsets. On FLEURS, the primary test, the difference was 19.21 percentage points.

| Kyrgyz test | Turkic CER | Control CER | Gap (pp) | 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| FLEURS | 25.53% | 44.74% | 19.21 | 18.58 to 19.87 |
| Common Voice | 37.79% | 52.36% | 14.58 | 14.05 to 15.06 |

FLEURS retained **750 of 977 clips** (263 of 350 sentences). The spelling rules excluded unsupported text, including digits and Latin letters. Common Voice retained **1,602 of 1,616 clips**. Three account IDs from Turkish training occur in 26 Common Voice test clips. Excluding those clips after scoring gives a 14.60-point gap. An account ID need not identify one speaker.

![Mean error rates for the two mixtures on the retained Kyrgyz tests](figures/transfer_results.svg)

## What the numbers mean

Hand-written rules map spelling to a shared alphabet. CER counts character edits in that alphabet, including spaces, divided by total reference characters. It does not measure Kyrgyz spelling accuracy or agreement with independently annotated speech sounds. No native-speaker validation of the Kyrgyz rules has been recorded.

Each cell averages three seeds. The gap is control minus Turkic, computed before rounding. Paired bootstrap intervals resample sentences with the trained models held fixed. They do not cover retraining or a different choice of corpora.

When predictions were reassigned to other sentences of similar duration, FLEURS CER rose to 85.84% for Turkic and 83.95% for control. The gap reversed to −1.89 points. This makes output length alone an unlikely explanation for the observed advantage.

[Full results and sensitivity checks](RESULTS.md) · [Scoring protocol](PILOT.md) · [Aggregate JSON](results/pilot.json)

## Experiment

| | Turkic | Non-Turkic control |
| --- | --- | --- |
| Training languages | Karakalpak, Uzbek, Turkish | Georgian, Hungarian, Welsh |
| Original audio | 60.00 h | 59.64 h |
| Model | 24.7M parameters | 24.7M parameters |
| Runs | 3 × 64,000 steps | 3 × 64,000 steps |

All models started from random weights. No pretrained encoder, language model or Kyrgyz-labelled training set was used. Integrity checks inspected Kyrgyz features and references before training. Model selection used donor development data. Scoring rules were finalized during training before the first Kyrgyz score.

This comparison cannot isolate language relatedness. Corpora and recording conditions differ. Karakalpak supplies 44.90% of Turkic labels per pass and has no speaker IDs. The Turkic schedule presented 11.89% more label characters overall. See [limitations](RESULTS.md#limitations) for tuning history and overlap checks.

## Reproduce

Use a clean clone on Linux x86-64 with Python 3.12 and [uv](https://docs.astral.sh/uv/). The pilot ran on a 4 GB RTX 3050 Laptop. Allow space for the datasets and CUDA environment. The corpus files alone can exceed 40 GB.

```sh
uv sync --locked --python 3.12 --extra dev
uv pip check
export PYTHONPATH=src
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q
.venv/bin/python scripts/figures.py --check
```

These CPU checks need no corpora. The lock targets Linux x86-64 and CUDA 12.6 wheels. A fresh virtual environment passed local tests. Full training from a clean clone has not been replicated.

For a new training run, use a compatible NVIDIA driver. Download Common Voice Scripted Speech 28.0 for `ky`, `tr`, `uz`, `ka`, `hu` and `cy` from [Mozilla Data Collective](https://mozilladatacollective.com). Put exactly one archive per language in `data/raw/` with the original `-<language>.tar.gz` suffix. Keep the tracked `start.json` and `pilot.json` to skip tuning.

```sh
export PYTHONPATH=src
.venv/bin/python scripts/download_public.py
.venv/bin/python -m nol_asr.prepare kaa ky_fleurs ky uz tr ka hu cy
.venv/bin/python -m nol_asr.check_data --include-tests
.venv/bin/python -m nol_asr.pilot freeze
sh scripts/run_pilot.sh
.venv/bin/python -m nol_asr.pilot score
```

Freeze once per new reproduction. Resume interrupted training with the launcher. Scoring checks donor digests and settings, then writes `runs/pilot/result.json` and local predictions. Never regenerate stores in a scored workspace. The published aggregates live separately under `results/`.

## Sources and license

| Source | Use | Reported license |
| --- | --- | --- |
| [Karakalpak Speech Corpus, Kadirbergenov, Tleumuratov and Nasiredinov](https://huggingface.co/datasets/atikuwu/karakalpak-speech-corpus) | Donor training and development | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Common Voice Scripted Speech 28.0, Mozilla and contributors](https://mozilladatacollective.com) | Donors and Kyrgyz evaluation | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| [FLEURS, Google, Conneau et al.](https://huggingface.co/datasets/google/fleurs) | Kyrgyz evaluation | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

The [Karakalpak corpus paper](https://zenodo.org/records/23291730) describes the source recordings. The [download script](scripts/download_public.py) pins the Karakalpak and FLEURS revisions. Local preparation filters clips and converts transcripts to the shared alphabet. Obtain the original corpora from their distributors under their terms. This repository distributes code and aggregate measurements only. No audio, corpus transcripts, account IDs, per-clip predictions or model weights are included.

Code: [MIT](LICENSE).
