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

## Protocol v2: the changes fixed after these results

The results above motivated a second protocol, [PROTOCOL_V2.md](PROTOCOL_V2.md), committed before any of its numbers existed. Tables in this section come from `tools/summarize_v2.py`.

### Change A: the blank-limit slide rule

| Set and metric | v1 rule | Rule v2 (blank limit) |
|---|---|---|
| NLM held out, specificity | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| NLM held out, auc | 0.56 (0.45 to 0.65) | 0.32 (0.22 to 0.41) |
| Colombia held out, specificity | 0.50 (0.25 to 0.75) | 0.08 (0.00 to 0.25) |
| Colombia held out, auc | 0.65 (0.41 to 0.86) | 0.64 (0.41 to 0.86) |
| NM-AIST, specificity, mean of 4 models (range) | 0.59 (0.25 to 1.00) | 0.33 (0.06 to 1.00) |
| NM-AIST, auc, mean of 4 models (range) | 0.65 (0.50 to 0.76) | 0.49 (0.47 to 0.50) |

### Change C: factors chosen without labels

| Model | Source | Validated white cell range (px) | At ×1: cells, median px | Factor | At factor: cells, median px |
|---|---|---|---|---|---|
| Trained without Colombia | nmaist_tanzania | 80 to 135 | 220, 173 | ×0.177 | 41, 85 |
| Trained without Colombia | colombia_ins | 80 to 135 | 468, 95 | ×1 | 468, 95 |
| Trained without Ghana | lacuna_ghana | 81 to 108 | 73, 109 | ×1 | 73, 109 |
| Trained without Ghana | nmaist_tanzania | 81 to 108 | 13, 133 | ×0.25 | 37, 97 |
| Trained without NLM | nlm_bangladesh | 82 to 138 | 589, 104 | ×1 | 589, 104 |
| Trained without NLM | nmaist_tanzania | 82 to 138 | 167, 186 | ×0.25 | 39, 108 |
| Trained without Shaka | nmaist_tanzania | 80 to 136 | 207, 172 | ×0.25 | 39, 111 |
| Trained without Shaka | shaka_tanzania | 80 to 136 | 24, 116 | ×1 | 24, 116 |

### Change C on NM-AIST (exploratory)

| Metric | Trained without Colombia | Trained without Ghana | Trained without NLM | Trained without Shaka | Mean | Range |
|---|---|---|---|---|---|---|
| Sensitivity | 0.47 (0.44 to 0.50) | 0.94 (0.93 to 0.96) | 0.54 (0.52 to 0.57) | 0.92 (0.91 to 0.94) | 0.72 | 0.47 to 0.94 |
| Specificity | 0.99 (0.98 to 0.99) | 0.97 (0.96 to 0.98) | 0.98 (0.98 to 0.99) | 0.65 (0.62 to 0.68) | 0.90 | 0.65 to 0.99 |
| AUC | 0.89 (0.88 to 0.90) | 0.97 (0.96 to 0.98) | 0.91 (0.90 to 0.93) | 0.93 (0.92 to 0.94) | 0.93 | 0.89 to 0.97 |
| Calibration error (ECE) | 0.08 | 0.04 | 0.06 | 0.07 | 0.06 | 0.04 to 0.08 |
| Referred to a microscopist | 0.33 (0.31 to 0.35) | 0.00 (0.00 to 0.00) | 0.42 (0.40 to 0.44) | 0.00 (0.00 to 0.00) | 0.19 | 0.00 to 0.42 |
| Infected, called negative, not referred | 0.31 (0.29 to 0.34) | 0.06 (0.04 to 0.07) | 0.19 (0.17 to 0.22) | 0.08 (0.06 to 0.09) | 0.16 | 0.06 to 0.31 |

Change A failed its criterion and is not adopted: on every set with confirmed uninfected units it lowered specificity or AUC, because the false parasite rate measured on blank validation fields does not carry to a new site.

Change C left all four held-out sources at their own scale, each with a median white blood cell inside the validated range, and resized NM-AIST in all four models, by ×0.18 or ×0.25. That matches the magnification NM-AIST shows: white blood cells of about 500 px against a validated 80 to 138 px. On NM-AIST, slide AUC rose in every model, from a mean of 0.65 to 0.93, and specificity from 0.59 to 0.90. Sensitivity rose in one model, from 0.01 to 0.94 for the model trained without Ghana, and fell in three, to 0.47, 0.54 and 0.92; the cut-off in parasites per field was chosen on the validation sources and is not tuned to the new site, so the gain in ranking shows in AUC more than at the operating point. Held-out results are unchanged, since no held-out source was resized.

Because NM-AIST revealed the mismatch that change C corrects, its NM-AIST results are exploratory. They show what a magnification mismatch costs and that white blood cells can measure and remove it without labels; the confirmatory test of the full recipe is on the Uganda and Bowen sets.

### Change B: MixStyle, run 1 against run 2 (AUC)

Run 2 retrains the four folds with MixStyle on the same sources and splits. Both runs are scored at the original scale, as criterion 2 specifies.

| Set | Run 1, v1 rule | Run 2, v1 rule | Run 1, rule v2 | Run 2, rule v2 |
|---|---|---|---|---|
| NLM held out | 0.56 (0.45 to 0.65) | 0.67 (0.58 to 0.75) | 0.32 (0.22 to 0.41) | 0.46 (0.37 to 0.55) |
| Colombia held out | 0.65 (0.41 to 0.86) | 0.64 (0.43 to 0.83) | 0.64 (0.41 to 0.86) | 0.65 (0.44 to 0.84) |
| NM-AIST, trained without Colombia | 0.60 (0.58 to 0.63) | 0.70 (0.68 to 0.72) | 0.49 (0.46 to 0.51) | 0.61 (0.59 to 0.63) |
| NM-AIST, trained without Ghana | 0.50 (0.50 to 0.50) | 0.51 (0.50 to 0.51) | 0.50 (0.50 to 0.50) | 0.51 (0.50 to 0.51) |
| NM-AIST, trained without NLM | 0.73 (0.70 to 0.75) | 0.73 (0.71 to 0.75) | 0.47 (0.44 to 0.49) | 0.42 (0.40 to 0.44) |
| NM-AIST, trained without Shaka | 0.76 (0.74 to 0.78) | 0.75 (0.73 to 0.77) | 0.50 (0.47 to 0.52) | 0.52 (0.49 to 0.54) |
| Mean over primary sets | 0.62 | 0.66 | 0.48 | 0.54 |

Criterion 2 is met under both rules. Under the v1 rule the mean AUC rose by 0.045 (95% paired interval 0.020 to 0.071); under rule v2 by 0.058 (0.035 to 0.084). The gain is concentrated: NLM held out rose from 0.56 to 0.67 (0.32 to 0.46 under rule v2), and NM-AIST in the model trained without Colombia from 0.60 to 0.70 under the v1 rule and from 0.49 to 0.61 under rule v2. Colombia held out and the other three NM-AIST models moved by 0.01 or less under the v1 rule; under rule v2 the model trained without Shaka rose from 0.50 to 0.52 and the model trained without NLM fell from 0.47 to 0.42. Sensitivity on Ghana held out, where every unit is infected, rose from 0.84 to 0.88; Shaka stayed at 0.99 to 1.00.

MixStyle is therefore kept: the full recipe is v2 training, the v1 slide rule and change C, and the final model is trained with MixStyle.

The MixStyle models in the layout of the primary tables, with the v1 slide rule and no resizing of the held-out sources. These are the models behind the phone app and the figures on the poster.

### MixStyle models, held-out source

| Metric | Colombia held out | Ghana held out | NLM held out | Shaka held out |
|---|---|---|---|---|
| Sensitivity | 0.93 (0.88 to 0.98) | 0.88 (0.87 to 0.89) | 1.00 (1.00 to 1.00) | 1.00 (0.99 to 1.00) |
| Specificity | 0.33 (0.08 to 0.58) | 0.83 (0.50 to 1.00) | 0.02 (0.00 to 0.06) | 0.25 (0.00 to 0.50) |
| AUC | 0.64 (0.43 to 0.83) | 0.86 (0.65 to 0.95) | 0.67 (0.58 to 0.75) | 0.81 (0.61 to 0.98) |
| Parasite F1 | 0.09 (0.06 to 0.13) | 0.39 (0.38 to 0.40) | 0.42 (0.36 to 0.48) | 0.42 (0.41 to 0.44) |
| White blood cell F1 | 0.79 (0.77 to 0.80) | 0.80 (0.79 to 0.80) | 0.83 (0.82 to 0.84) | 0.73 (0.69 to 0.75) |

### MixStyle models, NM-AIST before and after change C

| Metric | Arm | Trained without Colombia | Trained without Ghana | Trained without NLM | Trained without Shaka | Mean |
|---|---|---|---|---|---|---|
| Sensitivity | Original scale | 0.56 (0.53 to 0.59) | 0.02 (0.01 to 0.02) | 0.48 (0.45 to 0.51) | 0.60 (0.57 to 0.63) | 0.41 |
| Sensitivity | With change C | 0.64 (0.62 to 0.67) | 0.96 (0.95 to 0.97) | 0.73 (0.71 to 0.76) | 0.93 (0.91 to 0.94) | 0.82 |
| Specificity | Original scale | 0.71 (0.69 to 0.74) | 1.00 (1.00 to 1.00) | 0.83 (0.80 to 0.85) | 0.77 (0.74 to 0.79) | 0.83 |
| Specificity | With change C | 0.99 (0.98 to 1.00) | 0.98 (0.97 to 0.99) | 0.98 (0.97 to 0.99) | 0.84 (0.82 to 0.86) | 0.95 |
| AUC | Original scale | 0.70 (0.68 to 0.72) | 0.51 (0.50 to 0.51) | 0.73 (0.71 to 0.75) | 0.75 (0.73 to 0.77) | 0.67 |
| AUC | With change C | 0.94 (0.93 to 0.95) | 0.98 (0.97 to 0.98) | 0.92 (0.91 to 0.93) | 0.95 (0.94 to 0.96) | 0.94 |

## Bowen Nigeria, confirmatory

Bowen was scored once, after criterion 2, with the recipe it picked: the four v2 fold models, the v1 slide rule and change C. No model saw Bowen. The set holds the 474 thick-film images selected under section 8 of [PROTOCOL_V2.md](PROTOCOL_V2.md), 219 infected and 255 uninfected, and a unit is an image.

| Metric | Trained without Colombia | Trained without Ghana | Trained without NLM | Trained without Shaka | Mean | Range |
|---|---|---|---|---|---|---|
| Sensitivity | 0.21 (0.16 to 0.27) | 0.28 (0.22 to 0.35) | 0.50 (0.44 to 0.57) | 0.76 (0.71 to 0.82) | 0.44 | 0.21 to 0.76 |
| Specificity | 0.76 (0.71 to 0.81) | 0.92 (0.89 to 0.95) | 0.72 (0.66 to 0.78) | 0.48 (0.42 to 0.55) | 0.72 | 0.48 to 0.92 |
| AUC | 0.56 (0.50 to 0.61) | 0.60 (0.57 to 0.64) | 0.66 (0.61 to 0.71) | 0.65 (0.60 to 0.70) | 0.62 | 0.56 to 0.66 |
| Referred to a microscopist | 0.24 (0.20 to 0.27) | 0.00 (0.00 to 0.00) | 0.45 (0.41 to 0.49) | 0.00 (0.00 to 0.00) | 0.17 | 0.00 to 0.45 |
| Infected, called negative, not referred | 0.58 (0.52 to 0.65) | 0.72 (0.65 to 0.78) | 0.26 (0.20 to 0.32) | 0.24 (0.18 to 0.29) | 0.45 | 0.24 to 0.72 |

The recipe does not reach the WHO Level 1 standard of 90% sensitivity on Bowen. No model does: sensitivity ranged from 0.21 to 0.76 and slide AUC from 0.56 to 0.66. Scale is not the cause. Bowen white blood cells measured 126 to 183 px at their own scale, close to the validated range, so three models kept ×1 and the model trained without Colombia used ×0.5. With the same recipe the v2 models reached NM-AIST AUC 0.92 to 0.98, but NM-AIST is exploratory for change C; Bowen is the fresh test, and on it parasite detection at a new site remains the limiting step. Smear type in Bowen rests mainly on one reader, so some selected images may not be thick films.

## Limits of these results

Specificity rests on NLM (50 uninfected patients) and NM-AIST (1,071 uninfected photographs); for the other held-out sources it rests on 6 to 12 units. A slide result means a slide for Colombia, a patient for NLM and a photograph elsewhere, because that is the finest grouping each source publishes. NM-AIST has smear status but no boxes, so it measures slide calls only.

The Uganda set has not yet been scored; every choice above was fixed before it is seen, so it remains a fresh test.

Change C uses one factor per site. NM-AIST holds 146 photographs at 1640 × 922 beside 2,064 at 3840 × 2160, and one factor rescales the smaller ones wrongly; the results above include them as they are.
