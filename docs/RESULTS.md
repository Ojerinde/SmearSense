# SmearSense results: leave-one-source-out

Each fold trains DEIM-D-FINE-S on three of the four labelled sources and is scored on the fourth, which it never saw, and on NM-AIST Tanzania, which no fold trains on. Thresholds come from validation images of the training sources only (section 3 of [METHODS.md](METHODS.md)). Intervals are 95% cluster bootstrap intervals over slides, patients or photographs. The design is in [METHODS.md](METHODS.md); the numbers below are produced by `smearsense.score` and `tools/summarize_folds.py` from the saved predictions.

## Held-out source, primary analysis

| Metric | Colombia held out | Ghana held out | NLM held out | Shaka held out | Mean | Range |
|---|---|---|---|---|---|---|
| Unit of a slide result | slide | photograph | patient | photograph | | |
| Infected / uninfected units | 88 / 12 | 3,039 / 6 | 150 / 50 | 599 / 12 | | |
| Sensitivity | 0.77 (0.68 to 0.85) | 0.84 (0.83 to 0.86) | 1.00 (1.00 to 1.00) | 0.99 (0.99 to 1.00) | 0.90 | 0.77 to 1.00 |
| Specificity | 0.50 (0.25 to 0.75) | 0.83 (0.50 to 1.00) | 0.00 (0.00 to 0.00) | 0.25 (0.00 to 0.50) | 0.40 | 0.00 to 0.83 |
| AUC | 0.65 (0.41 to 0.86) | 0.84 (0.62 to 0.93) | 0.56 (0.45 to 0.65) | 0.80 (0.61 to 0.98) | 0.71 | 0.56 to 0.84 |
| Parasite recall | 0.29 (0.22 to 0.35) | 0.21 (0.20 to 0.22) | 0.79 (0.77 to 0.81) | 0.75 (0.73 to 0.76) | 0.51 | 0.21 to 0.79 |
| Parasite precision | 0.06 (0.04 to 0.10) | 0.73 (0.72 to 0.73) | 0.23 (0.18 to 0.27) | 0.30 (0.29 to 0.32) | 0.33 | 0.06 to 0.73 |
| Parasite F1 | 0.10 (0.07 to 0.15) | 0.33 (0.32 to 0.33) | 0.35 (0.30 to 0.41) | 0.43 (0.42 to 0.45) | 0.30 | 0.10 to 0.43 |
| White blood cell F1 | 0.80 (0.78 to 0.81) | 0.71 (0.70 to 0.72) | 0.82 (0.82 to 0.83) | 0.71 (0.67 to 0.73) | 0.76 | 0.71 to 0.82 |
| Density within 25% of truth | 0.06 (0.01 to 0.10) | not scored | 0.12 (0.07 to 0.17) | not scored | 0.09 | 0.06 to 0.12 |
| Calibration error (ECE) | 0.10 | 0.18 | 0.16 | 0.07 | 0.13 | 0.07 to 0.18 |
| Referred to a microscopist | 0.18 (0.11 to 0.25) | 0.00 | 0.01 (0.00 to 0.04) | 0.00 | 0.05 | 0.00 to 0.18 |
| Infected, called negative, not referred | 0.10 (0.05 to 0.17) | 0.16 (0.14 to 0.17) | 0.00 | 0.01 (0.00 to 0.01) | 0.07 | 0.00 to 0.16 |

Density is scored only where every white blood cell in a field is labelled (Colombia and NLM).

## NM-AIST Tanzania, never trained on

2,210 phone photographs with smear status, 1,139 infected and 1,071 uninfected; each photograph is one unit.

| Metric | Trained without Colombia | Trained without Ghana | Trained without NLM | Trained without Shaka | Mean | Range |
|---|---|---|---|---|---|---|
| Sensitivity | 0.62 (0.59 to 0.65) | 0.01 (0.00 to 0.01) | 0.68 (0.66 to 0.71) | 0.96 (0.95 to 0.97) | 0.57 | 0.01 to 0.96 |
| Specificity | 0.49 (0.46 to 0.52) | 1.00 (1.00 to 1.00) | 0.63 (0.60 to 0.66) | 0.25 (0.23 to 0.28) | 0.59 | 0.25 to 1.00 |
| AUC | 0.60 (0.58 to 0.63) | 0.50 (0.50 to 0.50) | 0.73 (0.70 to 0.75) | 0.76 (0.74 to 0.78) | 0.65 | 0.50 to 0.76 |
| Calibration error (ECE) | 0.09 | 0.43 | 0.03 | 0.22 | 0.19 | 0.03 to 0.43 |
| Referred to a microscopist | 0.52 (0.50 to 0.54) | 0.00 | 0.65 (0.63 to 0.67) | 0.00 | 0.29 | 0.00 to 0.65 |
| Infected, called negative, not referred | 0.17 (0.15 to 0.20) | 0.99 (0.99 to 1.00) | 0.08 (0.07 to 0.10) | 0.04 (0.03 to 0.05) | 0.32 | 0.04 to 0.99 |

## Batch-norm statistics re-estimated on the new site

Slide AUC without and with adaptation, from the same trained model.

| Fold | Held-out source | Held-out, adapted | NM-AIST | NM-AIST, adapted |
|---|---|---|---|---|
| Colombia held out | 0.65 | 0.77 | 0.60 | 0.20 |
| Ghana held out | 0.84 | 0.87 | 0.50 | 0.58 |
| NLM held out | 0.56 | 0.97 | 0.73 | 0.22 |
| Shaka held out | 0.80 | 0.69 | 0.76 | 0.51 |
| Mean | 0.71 | 0.82 | 0.65 | 0.38 |

## What the results show

White blood cells transfer to new sites: F1 stays between 0.71 and 0.82 in every fold. Parasites do not. Parasite F1 ranges from 0.10 to 0.43 depending on the site left out, and slide AUC from 0.56 to 0.84, so the detector is not yet a screening test for a site it has not seen.

The errors are mostly false parasites in clean fields. The two sets with enough uninfected units to measure specificity show it: with NLM held out, all 50 uninfected patients were called infected, and on NM-AIST the specificity of three folds lies between 0.25 and 0.63. The other held-out sources hold 6 to 12 uninfected units each, too few for their specificity to mean much, as their intervals show.

Which sources a model is trained on decides whether it works on a new one. Trained without Ghana, the model finds almost nothing on NM-AIST: only 0.5% of infected photographs hold even one parasite above the threshold, and the median top parasite score is 0.15 on infected and 0.08 on uninfected photographs. The ranking is still there below the threshold, but the count-based slide score cannot use it.

Re-estimating batch-norm statistics on the new site raised held-out AUC in three of four folds, from a mean of 0.71 to 0.82, and lifted NLM from 0.56 to 0.97. On NM-AIST it lowered AUC in three of four folds and reversed the ranking in two (0.20 and 0.22). Its effect depends on the site in ways that cannot be checked without labels from that site, so it is not used by default; the unadapted model is the primary result, as planned.

Referral holds its 10% bound on sites like the validation sites, and the results show how far that carries. The share of infected units called negative and not referred stayed at or below 0.10 on four of the eight test sets, and reached 0.99 on NM-AIST for the model trained without Ghana, which never referred because its validation sites gave no reason to. The bound is a property of the validation sites, not a guarantee on a new one.

## Limits of these results

Specificity rests on NLM (50 uninfected patients) and NM-AIST (1,071 uninfected photographs); for the other held-out sources it rests on 6 to 12 units. A slide result means a slide for Colombia, a patient for NLM and a photograph elsewhere, because that is the finest grouping each source publishes. NM-AIST has smear status but no boxes, so it measures slide calls only.

The Uganda set and the Bowen Nigeria set have not yet been scored, and every choice above was fixed before they are seen, so they serve as fresh tests of whatever changes these results motivate.
