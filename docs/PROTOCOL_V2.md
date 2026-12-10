# SmearSense protocol v2

The first leave-one-source-out run (recipe v1, [RESULTS.md](RESULTS.md)) detected parasites at sensitivity 0.90 on average but called most uninfected slides infected. This protocol fixes the two changes made in response, the endpoints they are judged on, and what counts as success, before any v2 result exists. Its git commit precedes every v2 number.

## 1. Diagnosis that motivates the changes

The diagnosis used only validation images of the training sources. No held-out image was read to design v2.

1. **The negative reference was wrong.** v1 called a unit uninfected when no parasite box was drawn on it. Ghana photograph 429 has no boxes but shows ring-stage parasites throughout, and v1's detector finds 88 parasites on it. That single image set the slide cut-off of two folds near 7.7 parasites per field. Ghana and Shaka publish no uninfected units at all, so their v1 specificities, from 6 and 12 units, do not measure specificity.
2. **The slide score was not comparable across sites.** On infected validation units the median of predicted parasites per field is 109 on Ghana, 24 on NLM, 4 on Shaka and 2 on Colombia, because photographs differ in area and films in thickness. A single cut-off in that unit cannot serve every site.
3. **Too few negatives to place a cut-off.** Under a correct reference, the validation sets hold 9 uninfected units in three folds and 1 in the fold that holds out NLM.
4. **The detector is sensitive to how a site's images look.** Re-estimating batch-norm statistics on the new site raised held-out AUC in three folds, NLM from 0.56 to 0.97, so low-level image statistics move the detector's output. The same step lowered AUC on NM-AIST in three folds, so it cannot be applied blind at a new clinic.

## 2. Change A: the slide decision (scoring only)

**Reference standard.** A unit (slide, patient, or photograph where no slide is recorded) is infected when any of its fields holds an annotated parasite, or when its publisher records it as infected. It is uninfected only when its publisher records it as uninfected (NLM uninfected patients, NM-AIST, Bowen) or when the source annotates every parasite in every field and the unit holds none (Colombia, NLM). Units of Ghana and Shaka without parasite boxes have no reference and are not scored; those two sources report sensitivity only. This follows STARD 2015, which requires the reference standard and its rationale to be stated.

**Slide measure.** The unit's predicted parasites divided by its predicted white blood cells, the unit in which WHO counts parasites (MM-SOP-09); multiplied by 8,000 it is a density in parasites per microlitre. White blood cell detection is the part of v1 that transfers between sites (F1 0.71 to 0.82).

**Cut-off from blank fields.** CLSI EP17-A2 places a detection limit above the readings of blank samples, the limit of blank being their 95th percentile. Here a blank is a validation field from a fully annotated source (Colombia, NLM) with no annotated parasite. Over the blank fields, the false parasite rate per white blood cell is λ = Σ false parasites / Σ predicted white blood cells, and the dispersion is the Pearson statistic φ = Σ (n_i − λ w_i)² / (λ w_i) / (m − 1) over the m blank fields (quasi-Poisson, McCullagh and Nelder 1989), floored at 1. A unit with W predicted white blood cells and n predicted parasites is compared with the count a blank unit of the same size would give: negative binomial with mean λW and variance φλW (Poisson when φ = 1). The unit is called infected when the upper tail probability P(N ≥ n) is below 0.05, the EP17 level. The slide score for ranking and calibration is z = ln 0.05 − ln P(N ≥ n), which is positive exactly when the unit is called infected.

**Unchanged.** Parasite and white blood cell score thresholds (F1 on validation), temperature scaling of z and conformal risk control of referral at α = 0.10, all fitted on validation units under the new reference standard; centre matching; the cluster bootstrap.

## 3. Change B: training (one change)

The backbone becomes HGNetv2 with MixStyle after its first two stages (Zhou et al., ICLR 2021), with the official settings p = 0.5, α = 0.1 and random pairing within the batch. MixStyle re-styles shallow feature maps with statistics mixed from another training image, so the detector learns to ignore the statistics that batch-norm re-estimation showed to matter, without using any image from the new site. It adds no parameters and is the identity at inference, so the deployed network is unchanged in size and speed. Everything else is recipe v1: data, sampler, augmentation, schedule, seed and checkpoint choice. Batch-norm re-estimation is not run in v2.

Stronger colour augmentation was considered and not chosen: Tellez et al. (Medical Image Analysis 2019) found strong and light colour augmentation to perform alike.

## 4. Runs

1. v1 predictions rescored under change A. This isolates the effect of the decision rule.
2. Four v2 folds, same sources and splits, scored under change A. Against run 1 this isolates the effect of MixStyle.
3. Confirmatory sets, scored once after runs 1 and 2 are reported: Bowen (thick images agreed by both reviewers) and Lacuna Uganda, each by the four v2 fold models, none of which saw them. The final model trains on all five sources, so it is scored on Bowen only.

## 5. Endpoints

**Primary.** Sensitivity and specificity of the slide call, and AUC of the slide score z, on every test set with uninfected units under the reference standard: NLM and Colombia when held out, and NM-AIST for every fold.

**Secondary.** Sensitivity on Ghana and Shaka when held out; parasite and white blood cell F1; parasite density within 25% of the reference (Colombia, NLM); referral rate and the share of infected units missed and not referred; calibration error.

All with 95% cluster bootstrap intervals. Every fold and test set is reported, including those that get worse.

## 6. Success criteria

1. **Change A helps** if the mean balanced accuracy, (sensitivity + specificity) / 2, over the primary test sets rises from v1's rule to change A on the same v1 predictions, with the 95% interval of the paired difference above zero.
2. **Change B helps** if the mean AUC over the primary test sets rises from run 1 to run 2, with the 95% interval of the paired difference above zero. If it does not, v2 keeps change A with the v1 detector, and the final model is trained without MixStyle.
3. **The confirmatory claim** is the sensitivity and specificity with intervals on Bowen and Uganda, set against the WHO Level 1 detection standard of 90%. The result is reported whether or not it reaches that standard.

Paired differences resample the same units for both arms. Thresholds, rules and criteria above are not changed after any v2 result is seen; any later analysis is labelled exploratory.
