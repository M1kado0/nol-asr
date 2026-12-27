# Kyrgyz pilot results

The Turkic mixture had 19.21 percentage points lower shared-alphabet CER on retained FLEURS Kyrgyz (paired sentence 95% interval 18.58 to 19.87). On retained Common Voice Kyrgyz the difference was 14.58 points (14.05 to 15.06). These are estimates for the six trained models. They do not predict performance on Kazakh.

## Frozen comparison

For each seed, divide the sum of Levenshtein distances by the total reference length, including spaces. Multiply by 100, then average over seeds. Values below use percentages. Gaps use control minus Turkic in percentage points. Round only after computing each statistic.

| Test | Mixture | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD | Half-shift | Duration match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FLEURS | Turkic | 25.59 | 25.13 | 25.88 | 25.53 | 0.38 | 94.84 | 85.84 |
| FLEURS | Control | 45.24 | 44.71 | 44.29 | 44.74 | 0.48 | 92.59 | 83.95 |
| Common Voice | Turkic | 38.02 | 37.50 | 37.84 | 37.79 | 0.27 | 92.40 | 89.50 |
| Common Voice | Control | 52.60 | 52.47 | 52.02 | 52.36 | 0.31 | 90.08 | 87.30 |

The 2,000 paired bootstrap draws (seed 0) group all readings of a sentence together and use the same draws across models. The intervals omit variability from retraining and selecting other corpora. FLEURS lacks usable speaker IDs here. [Aggregate results](results/pilot.json) include seed-pair differences and leave-one-pair-out estimates. Omitting any seed pair leaves a gap between 18.99 and 19.61 points on FLEURS.

All [pilot checks](PILOT.md) passed. Each final donor dev mean was below 40%. Both FLEURS sample SDs were below 2 points. Both mixtures scored lower CER on matched pairs than under either reassignment. The sign of the gap was not a pass criterion.

## Mismatch controls

![FLEURS error rates when predictions are assigned to other sentences](figures/mismatch_controls.svg)

Half-shift rotates predictions by half the test set. The duration control averages 100 permutations that avoid the original sentence. The gap under duration reassignment was −1.89 points on FLEURS and −2.20 on Common Voice. This comparison cannot quantify the causal effect of language relatedness.

| Duration difference | Mean | 95th percentile | Max | Assignments exceeding 5% |
| --- | ---: | ---: | ---: | ---: |
| FLEURS | 0.104 s | 0.30 s | 7.08 s | 600 / 75,000 |
| Common Voice | 0.015 s | 0.06 s | 0.41 s | 200 / 160,200 |

The 5% window applies to initial bins. Merging bins to avoid sentence collisions can widen it.

## Sensitivity to scoring rules

| Transformation of references and predictions | FLEURS gap | Common Voice gap |
| --- | ---: | ---: |
| Original | 19.21 | 14.58 |
| Remove spaces | 15.57 | 11.14 |
| q → k | 18.32 | 14.17 |
| ʁ → ɡ | 19.18 | 14.57 |
| ɯ → i | 19.08 | 15.31 |
| æ → a | 19.90 | 18.12 |
| ŋ → n | 19.41 | 14.70 |
| All five merges | 19.05 | 18.57 |

[Per-seed results and intervals](results/sensitivity.json). These changes operate on saved strings. They cannot show what would happen under a different training alphabet. They cover four of the eight symbols that the control mixture heard least ([symbol support](#symbol-support)). The Kyrgyz references contain no `æ`. The Turkic models sometimes predict it. The control mixture has no training examples of `æ`.

## Word errors

This check was added after scoring. Words are space-separated strings in the shared alphabet, so the values do not describe Kyrgyz spelling. Insertions can push the rate above 100%.

| Test | Mixture | Seed 1 | Seed 2 | Seed 3 | Mean WER |
| --- | --- | ---: | ---: | ---: | ---: |
| FLEURS | Turkic | 84.97 | 84.62 | 85.29 | 84.96 |
| FLEURS | Control | 103.72 | 103.59 | 101.38 | 102.90 |
| Common Voice | Turkic | 93.85 | 93.96 | 94.23 | 94.01 |
| Common Voice | Control | 107.70 | 109.25 | 108.46 | 108.47 |

No model transcribed any test clip without an error. The transcripts are not usable. No supervised or pretrained system was tested on these clips, so the pilot has no reference point for a good score.

## Symbol support

Also added after scoring. The mixtures did not hear every Kyrgyz sound equally often. The table lists each symbol of the Kyrgyz references that has at least twice as many training labels in one mixture. Shares are of all reference characters, including spaces.

| Symbol | Kyrgyz spelling | Turkic labels | Control labels | FLEURS | Common Voice |
| --- | --- | ---: | ---: | ---: | ---: |
| `ɯ` | ы | 102,646 | 32,242 | 4.15% | 4.62% |
| `q` | к with back vowels | 38,989 | 4,728 | 3.18% | 3.36% |
| `y` | ү | 16,683 | 3,731 | 2.51% | 1.99% |
| `j` | й, and in я ю ё | 61,329 | 19,036 | 1.97% | 2.14% |
| `ǰ` | ж | 8,169 | 1,765 | 1.66% | 1.50% |
| `ʁ` | г with back vowels | 14,011 | 3,512 | 1.54% | 1.58% |
| `č` | ч | 13,109 | 5,338 | 1.12% | 1.39% |
| `ŋ` | ң | 16,253 | 1,813 | 0.39% | 0.26% |
| `o` | о | 49,345 | 102,116 | 3.56% | 3.33% |
| `v` | в | 8,726 | 49,838 | 0.23% | 0.33% |
| `c` | ц | 2,484 | 15,662 | 0.16% | 0.14% |
| `χ` | х | 7,313 | 15,383 | 0.12% | 0.06% |

A minimum-edit alignment assigns each error to a reference character that was replaced or dropped, or to an insertion. The last two columns split the CER gap, in points.

| Reference characters | FLEURS share | Missed by Turkic | Missed by control | FLEURS gap | Common Voice gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eight symbols, at least 2× more Turkic labels | 16.51% | 40.8% | 86.5% | 7.54 | 6.45 |
| Comparable support | 66.80% | 16.9% | 28.5% | 7.72 | 5.34 |
| Four symbols, at least 2× more control labels | 4.07% | 37.8% | 28.9% | −0.36 | −0.99 |
| Spaces | 12.62% | 13.5% | 42.3% | 3.63 | 2.95 |
| Insertions | | | | 0.67 | 0.83 |

The eight symbols account for 7.54 of the 19.21 points on FLEURS. With comparable support the Turkic models still miss fewer characters. Alignments are not unique. Breaking ties the other way changes the eight-symbol part to 7.51 and moves up to 1.5 points from the other rows to insertions. The split describes where errors fall. It does not show how a control mixture with equal support would score.

[Aggregates for both sections](results/diagnostics.json) come from `PYTHONPATH=src .venv/bin/python scripts/diagnostics.py`, given the original local stores and saved predictions. The script first verifies all 12 original CER values.

### Post-hoc check on donor speech

The pilot's Welsh rule writes the glide in words like `iaith` as `i`. Hungarian supplied all the control mixture's `j` labels. On Kyrgyz FLEURS the control models wrote `i` for 29% of reference `j` symbols and dropped 31%. Errors on `j` account for 1.48 of the 19.21 points under the same alignment rule.

On their own development speech the control models missed 5% of Hungarian `j`, 5% of Georgian `q` and 11% of Welsh `ɯ`. On Kyrgyz FLEURS they missed 97 to 99% of the same symbols. Recognition of these labels transferred poorly to Kyrgyz.

## Test coverage

- FLEURS retained 750/977 clips, 263/350 sentences and 92,935 reference characters. The 227 excluded clips averaged 14.47 seconds versus 11.20 for retained clips. Of those excluded, 184 contained digits and 67 contained Latin letters. These categories overlap. Performance on excluded clips is unknown.
- Common Voice retained 1,602/1,616 test clips with 74,411 reference characters. Thirteen failed the 3–24 symbols/second filter and one failed conversion. An earlier report counted 32 rejections across repeated split reads and cited the validated pool of 30,828. Rechecking the test table confirmed the same 1,602 clips in the same order with unchanged labels. The original scores stand.

## Post-hoc Common Voice account check

Three known Turkish training accounts overlap 26 Kyrgyz test clips (993 reference characters). The second row removes those clips from all six prediction lists. Both intervals below resample **accounts** rather than sentences, grouping every recording of each sampled account together (2,000 paired draws, seed 0).

| Subset | Clips | Accounts | Turkic | Control | Gap | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All retained | 1,602 | 144 | 37.79% | 52.36% | 14.58 | 13.81 to 15.35 |
| No known training account | 1,576 | 141 | 37.87% | 52.47% | 14.60 | 13.79 to 15.37 |

The filtered subset contains 73,418 characters. Its gap is 0.025 points higher before rounding. This check does not estimate retraining without the accounts or guarantee speaker independence. The original comparison remains primary. [Account aggregates](results/cv_accounts.json) can be regenerated with `PYTHONPATH=src .venv/bin/python scripts/cv_accounts.py` given the original local stores and saved predictions. The script verifies the six original CV scores first.

## Training budgets

| Quantity | Turkic | Control |
| --- | ---: | ---: |
| Original clips | 37,168 | 40,183 |
| Groups after joining | 13,693 | 13,880 |
| Feature hours per pass | 60.057 | 59.701 |
| Label characters per pass | 2,447,013 | 2,140,786 |
| Mean feature hours presented over 64,000 steps | 2,833.32 | 2,877.17 |
| Mean label characters presented | 115.44M | 103.17M |
| Final donor dev CER, seeds 1 / 2 / 3 | 9.28 / 9.43 / 9.41 | 7.58 / 7.33 / 7.64 |

![Training curves on each mixture's own development languages](figures/training_curves.svg)

[Curves](results/dev.json) use means of the three rounded dev scores logged at each check. Final values in the table use the scores recomputed from final weights. The development languages differ between mixtures.

## Limitations

- Karakalpak accounts for 44.90% of one pass of Turkic labels. The Turkic mixture contains 14.30% more characters per pass and presented 11.89% more over training. Control presented 1.55% more feature hours. Scheduled exposure includes batches with skipped optimizer updates. The effect of any single donor is unknown.
- Eight Kyrgyz sounds have at least twice as many training labels in the Turkic mixture and account for 7.54 of the 19.21 points on FLEURS. The comparison therefore mixes language choice with which sounds each mixture contains.
- Two Turkish train accounts occur in 12 Uzbek dev groups. One Georgian train account occurs in a Turkish dev group across mixtures. Before joining clips, four Turkish and one Uzbek normalized label sequences recur across train and dev. The current reports flag these same-language collisions without altering historical selection. Filtering after training cannot undo any effect on tuning.
- The augmentation start was selected on Turkic. The learning rate was selected on both mixtures. After an earlier Turkic run stalled at 98.20% donor dev CER, all six models restarted with smaller residual projections. No Kyrgyz scores guided this change.
- Training started at `9ba3340`. The manifest and scoring amendment at `6b2a7f9` came during training after donor dev results were visible. The digests cannot certify earlier inputs. Predictions are indexed by order without embedded clip IDs. A separate arithmetic audit reproduced all 12 target CERs from saved outputs. It did not independently retrain the models.

## Reproduction status

The release lock has the same package versions as the environment that trained the pilot, including PyTorch 2.14.1+cu126 and torchaudio 2.11.0+cu126. The one exception is setuptools, raised from 78.1.0 to 84.2.1 because of published vulnerabilities. The CPU checks cover synthetic training and scoring. They do not establish identical GPU training. Run `python scripts/figures.py --check` to compare the charts and README table with the committed aggregates.
