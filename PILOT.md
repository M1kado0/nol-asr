# Pilot scoring amendment, 2026-12-25

Approved during training at revision `9ba3340`, before the first Kyrgyz score. We had seen donor development results. The pilot compares two specific mixtures under one transcription system. It cannot isolate the effect of language family.

## Selection and access

Use the six final checkpoints, seeds 1 to 3 per mixture, at step 64,000. Require the agreed settings, a complete final dev record and a matching checkpoint step. Record donor file digests before scoring. These digests were introduced during training and cannot certify earlier file contents.

The original integrity check opened Kyrgyz features and labels. It checked transcript overlap and reported symbol coverage. Only donor data went into fitting and model selection. The training commands now run donor checks alone. The original Turkic seed 1 stalled at about 98% dev CER. We restarted all six with residual output projections scaled by 0.1 at initialization. The learning rate was selected before that change.

The Turkic schedule presents about 11.9% more label characters. The control presents about 1.5% more audio. Two Turkish training account IDs recur in 12 Uzbek dev groups. Report donor CER again after excluding known train IDs across the entire mixture. Keep the original dev sets for decisions. Karakalpak has no speaker IDs.

## Decisions

Use retained Kyrgyz FLEURS clips and pooled shared-alphabet CER including spaces. Report Common Voice separately even if the direction reverses. Use unrounded values throughout.

- Each run must have an unweighted mean of its three final donor dev CERs at or below 40%. Recompute from the final weights because logs round CER.
- Each mixture must have sample SD at or below 2 percentage points across its three FLEURS scores.
- For each mixture, mean FLEURS CER must be strictly below both the historical half-shift CER and the mean duration-matched permutation CER. Disagreement leaves the signal unresolved. Do not advance on an unresolved signal.

A Turkic loss alone does not stop the study. The 5-point threshold belongs to the Kazakh study only.

## Duration control

Sort by feature frames, breaking ties by store order. Start each bin at the shortest remaining clip. Include up to ten clips within 5% of that length. Merge an infeasible bin with the next bin, or the preceding bin at the end, until no sentence occupies more than half of any bin. Fail if no complete assignment exists. Sentence identity uses stored text with case and whitespace normalized.

Draw 100 permutations with NumPy PCG64 seed 0. Within each bin shuffle sentence groups and readings within each group. Rotate by a uniform integer from the largest group size through bin size minus that size, inclusive. Every clip receives exactly one output from a different sentence. Reuse these assignments across all six models. Report coverage and absolute duration differences. The comparison evaluates sensitivity to content conditional on approximate length.

## Secondary analyses

Report control minus Turkic CER and a 95% paired sentence bootstrap interval (2,000 draws, seed 0) conditional on these models. Show each seed pair and each leave-one-pair-out mean. Repeat the comparison without spaces, with all five sound merges and with each merge separately. These analyses cannot change the decision. Save local predictions and never select checkpoints on Kyrgyz.
