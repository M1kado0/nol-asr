# Zero hours of Kazakh

Can a speech recognizer learn Kazakh without hearing any? This project trains models from scratch on related Turkic languages and tests them on a language they never heard.

**Status:** the pilot is training. It has no results yet.

## Pilot

The pilot checks that the effect can be measured before any Kazakh is used. **It tests Kyrgyz, not Kazakh.**

| | Turkic mixture | Control mixture |
| --- | --- | --- |
| Languages, about 20 h each | Karakalpak, Uzbek, Turkish | Georgian, Hungarian, Welsh |
| Models | 3 seeds | 3 seeds |

- **Model:** Conformer-CTC, 24.7M parameters, random initialization. No pretrained encoder and no language model.
- **Output:** a shared phonetic alphabet. Hand-written rules convert each spelling, so all languages use the same symbols.
- **Tests:** FLEURS Kyrgyz (750 clips) and the Common Voice Kyrgyz test split (1,602 clips).
- **Metric:** character error rate (CER) in the shared alphabet. The interval resamples sentences, and seed spread is shown separately.
- **Controls:** equal hours, a limit of 0.5 h per known speaker, each training sentence used once. The Karakalpak corpus has no speaker labels.
- **Order:** settings are chosen on the training languages only. Kyrgyz is scored once, after all six models finish.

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
.venv/bin/python -m nol_asr.check_data
sh scripts/run_pilot.sh                  # resumes if interrupted
.venv/bin/python -m nol_asr.pilot score
```

## Data

| Corpus | Used for | License |
| --- | --- | --- |
| [Karakalpak Speech Corpus](https://huggingface.co/datasets/atikuwu/karakalpak-speech-corpus) | training | CC BY 4.0 |
| Common Voice 28.0 | training, Kyrgyz test | CC0 1.0 |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | Kyrgyz test | CC BY 4.0 |

This repository contains no audio or transcripts from these corpora.

## License

Code: MIT.
