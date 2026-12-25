# Zero hours of Kazakh

Can a speech recognizer learn Kazakh without hearing any? This project trains models from scratch on related Turkic languages and tests them on a language they never heard.

**Status:** the pilot is training. It has no results yet.

## Pilot

The pilot compares two specific training mixtures on **Kyrgyz** before the Kazakh evaluation. It cannot isolate language relatedness as the cause of a difference.

| | Turkic mixture | Control mixture |
| --- | --- | --- |
| Languages, about 20 h each | Karakalpak, Uzbek, Turkish | Georgian, Hungarian, Welsh |
| Models | 3 seeds | 3 seeds |

- **Model:** Conformer-CTC, 24.7M parameters, random initialization. No pretrained encoder and no language model.
- **Output:** a shared phonetic alphabet. Hand-written rules convert each spelling, so all languages use the same symbols.
- **Tests:** FLEURS Kyrgyz (750 clips) and the Common Voice Kyrgyz test split (1,602 clips).
- **Metric:** character error rate (CER) in the shared alphabet. The interval resamples sentences, and seed spread is shown separately.
- **Controls:** about 60 h per mixture, with a cap of 0.5 h per known speaker per language. The Karakalpak corpus has no speaker labels. The Turkic schedule presents 11.9% more label characters.
- **Order:** settings are chosen on the training languages only. The original training checks read Kyrgyz features and labels for integrity checks. Kyrgyz scoring waits for all six final checkpoints.

Turkic seed 1 stalled at about 98% donor dev CER. We restarted the pilot with smaller initial residual projections. [Pilot scoring rules](PILOT.md) document the change and the cross-language account overlap. The primary decision uses FLEURS and two mismatch controls. Common Voice is reported separately.

## Next

The main study compares four mixtures on Kazakh, with a supervised Kazakh model as the reference.

## Reproduce

You need an NVIDIA GPU with 4 GB of memory, about 50 GB of disk and Python 3.12.

```sh
uv venv && uv pip install -e ".[dev]"
.venv/bin/python scripts/download_public.py
```

Download Common Voice Scripted Speech 28.0 for Kyrgyz, Turkish, Uzbek, Hungarian, Welsh and Georgian from [Mozilla Data Collective](https://mozilladatacollective.com) into `data/raw/`. Then:

```sh
export PYTHONPATH=src
.venv/bin/python -m nol_asr.prepare kaa ky_fleurs ky uz tr ka hu cy
.venv/bin/python -m nol_asr.check_data --include-tests  # separate integrity check
.venv/bin/python -m nol_asr.pilot freeze                # once per reproduction
sh scripts/run_pilot.sh                  # resumes if interrupted
.venv/bin/python -m nol_asr.pilot score
```

The frozen pilot uses the tracked `start.json` and `pilot.json`. Keep both files. Scoring verifies donor digests and run settings. It writes `runs/pilot/result.json` and per-model predictions locally.

## Data

| Corpus | Used for | License |
| --- | --- | --- |
| [Karakalpak Speech Corpus](https://huggingface.co/datasets/atikuwu/karakalpak-speech-corpus) | training | CC BY 4.0 |
| Common Voice 28.0 | training, Kyrgyz test | CC0 1.0 |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | Kyrgyz test | CC BY 4.0 |

This repository contains no audio or transcripts from these corpora.

## License

Code: MIT.
