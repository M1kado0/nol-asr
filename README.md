# Zero hours of Kazakh

Can a speech recognizer learn Kazakh without hearing any? This project trains models from scratch on related Turkic languages and tests them on a language they never heard.

**Status:** the Kyrgyz pilot is scored. There are no Kazakh results yet.

## Result

On Kyrgyz, which neither mixture trained on, the Turkic mixture made far fewer errors than the control mixture.

| Test set | Turkic mixture | Control mixture | Control minus Turkic, 95% interval |
| --- | --- | --- | --- |
| FLEURS Kyrgyz, primary | **25.5%** (25.1 to 25.9) | 44.7% (44.3 to 45.2) | 19.2 points (18.6 to 19.9) |
| Common Voice Kyrgyz | 37.8% (37.5 to 38.0) | 52.4% (52.0 to 52.6) | 14.6 points (14.1 to 15.1) |

The numbers are character error rates in the shared phonetic alphabet, pooled, spaces included. Lower is better. Each cell is the mean of three seeds with their range. The interval resamples sentences and does not include seed spread.

- **Control checks:** when each output is paired with another clip of similar length, FLEURS CER is 85.8% (Turkic) and 83.9% (control). Both models respond to the content of the audio.
- **Robustness:** without spaces the FLEURS gap is 15.6 points. With all five close sound pairs merged it is 19.0.
- **On their own languages** the control models did better (7.3 to 7.6%) than the Turkic ones (9.3 to 9.4%).

All gates fixed in [the scoring rules](PILOT.md) passed.

### What this does not show

- Nothing about Kazakh yet.
- That language relatedness causes the gap. These are two particular mixtures, with different corpora, domains and recording conditions.
- The Karakalpak corpus, a close relative of Kyrgyz, supplies 45% of the Turkic labels. The Turkic training schedule also presented 11.9% more label characters than the control one.
- CER is measured on sounds, not on Kyrgyz spelling. The conversion rules are hand-written, and no Kyrgyz speaker has checked them.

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
- **Order:** settings are chosen on the training languages only. The original training checks read Kyrgyz features and labels for integrity checks. Kyrgyz was scored once, after all six final checkpoints.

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
