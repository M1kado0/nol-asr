# Nol-ASR: zero hours of Kazakh

**Kyrgyz pilot.** Can a speech recognizer trained from scratch on other languages transcribe a language it never trained on? Neither mixture tested here transcribes Kyrgyz well enough to use. The training mixture still made a large difference. The Turkic one led to far fewer character errors than the non-Turkic one. The planned Kazakh study has no results yet.

Six Conformer-CTC models, three per mixture, each learned from about 60 hours of speech. Training all six took about 25 hours on a 4 GB laptop GPU. On FLEURS, the primary test, the gap between the mixtures was 19.21 percentage points.

| Kyrgyz test | Turkic CER | Control CER | Gap (pp) | 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| FLEURS | 25.53% | 44.74% | 19.21 | 18.58 to 19.87 |
| Common Voice | 37.79% | 52.36% | 14.58 | 14.05 to 15.06 |

**These are not usable transcripts.** On FLEURS the word error rate in the same alphabet is 85.0% for Turkic and 102.9% for control. No clip came out without an error. No supervised or pretrained system was tested, so these values are not comparable with published CER or WER.

FLEURS retained **750 of 977 clips** (263 of 350 sentences). The spelling rules excluded unsupported text, including digits and Latin letters. Common Voice retained **1,602 of 1,616 clips**. Three account IDs from Turkish training occur in 26 Common Voice test clips. Excluding those clips after scoring gives a 14.60-point gap. An account ID need not identify one speaker. The 1,602 clips come from only 144 accounts. Resampling accounts instead of sentences widens the Common Voice interval to 13.81 to 15.35.

![Mean error rates for the two mixtures on the retained Kyrgyz tests](figures/transfer_results.svg)

## What the numbers mean

Hand-written rules map spelling to a shared alphabet of 37 sounds. For example, `кыргыз тили` becomes `qɯrʁɯz tili`. CER counts character edits in that alphabet, including spaces, divided by total reference characters. It does not measure Kyrgyz spelling accuracy or agreement with independently annotated speech sounds. No native-speaker validation of the Kyrgyz rules has been recorded.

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

**Model.** 16 Conformer blocks of width 256 with 4 attention heads and convolution kernel 31, trained with CTC. Two strided convolutions turn 10 ms feature frames into 40 ms steps. Unlike the original Conformer, it has no positional encoding and uses LayerNorm inside the convolution module. Decoding is greedy.

All models started from random weights. No pretrained encoder, language model or Kyrgyz-labelled training set was used. Integrity checks inspected Kyrgyz features and references before training. Model selection used donor development data. Scoring rules were finalized during training before the first Kyrgyz score.

This comparison cannot isolate language relatedness. Corpora and recording conditions differ. Karakalpak supplies 44.90% of Turkic labels per pass and has no speaker IDs. The Turkic schedule presented 11.89% more label characters overall.

The control mixture also heard some Kyrgyz sounds far less often. Eight sounds have at least twice as many training labels in the Turkic mixture. They are 16.5% of FLEURS reference characters and account for 7.5 of the 19.2 points. Where support is comparable, the Turkic models still miss fewer characters (16.9% against 28.5%). See [symbol support](RESULTS.md#symbol-support) and [limitations](RESULTS.md#limitations).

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

To repeat the pilot, check out the tag `v0.1` first. The spelling rules on `main` have changed since then and give different training labels.

For a new training run, use a compatible NVIDIA driver. Download Common Voice Scripted Speech 28.0 for `ky`, `tr`, `uz`, `ka`, `hu` and `cy` from [Mozilla Data Collective](https://mozilladatacollective.com). This needs an account there and acceptance of its terms. Put exactly one archive per language in `data/raw/`. Our files arrived as `<number>-cv-corpus-28.0-2026-12-04-<language>.tar.gz`. If yours have other names, rename them to end in `-<language>.tar.gz`, for example `cv28-ky.tar.gz`. Keep the tracked `start.json` and `pilot.json` to skip tuning.

```sh
export PYTHONPATH=src
.venv/bin/python scripts/download_public.py
.venv/bin/python -m nol_asr.prepare kaa ky_fleurs ky uz tr ka hu cy
.venv/bin/python -m nol_asr.check_data --include-tests
.venv/bin/python -m nol_asr.pilot freeze
sh scripts/run_pilot.sh
.venv/bin/python -m nol_asr.pilot score
```

Freeze once per new reproduction. The launcher writes to `runs/pilot.log` and resumes interrupted training when started again. Scoring checks donor digests and settings, then writes `runs/pilot/result.json` and local predictions. Never regenerate stores in a scored workspace. The published aggregates live separately under `results/`.

## Sources and license

| Source | Use | Reported license |
| --- | --- | --- |
| [Karakalpak Speech Corpus, Kadirbergenov, Tleumuratov and Nasiredinov](https://huggingface.co/datasets/atikuwu/karakalpak-speech-corpus) | Donor training and development | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Common Voice Scripted Speech 28.0, Mozilla and contributors](https://mozilladatacollective.com) | Donors and Kyrgyz evaluation | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| [FLEURS, Google, Conneau et al.](https://huggingface.co/datasets/google/fleurs) | Kyrgyz evaluation | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

The [Karakalpak corpus paper](https://zenodo.org/records/23291730) describes the source recordings. The [download script](scripts/download_public.py) pins the Karakalpak and FLEURS revisions. Local preparation filters clips and converts transcripts to the shared alphabet. Obtain the original corpora from their distributors under their terms. This repository distributes code and aggregate measurements only. No audio, corpus transcripts, account IDs, per-clip predictions or model weights are included.

Code: [MIT](LICENSE).
