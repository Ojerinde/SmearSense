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
3. Confirmatory sets, scored once after runs 1 and 2 are reported: Bowen (thick images under the selection rule of section 8) and Lacuna Uganda, each by the four v2 fold models, none of which saw them. The final model trains on all five sources, so it is scored on Bowen only.

## 5. Endpoints

**Primary.** Sensitivity and specificity of the slide call, and AUC of the slide score z, on every test set with uninfected units under the reference standard: NLM and Colombia when held out, and NM-AIST for every fold.

**Secondary.** Sensitivity on Ghana and Shaka when held out; parasite and white blood cell F1; parasite density within 25% of the reference (Colombia, NLM); referral rate and the share of infected units missed and not referred; calibration error.

All with 95% cluster bootstrap intervals. Every fold and test set is reported, including those that get worse.

## 6. Success criteria

1. **Change A helps** if the mean balanced accuracy, (sensitivity + specificity) / 2, over the primary test sets rises from v1's rule to change A on the same v1 predictions, with the 95% interval of the paired difference above zero.
2. **Change B helps** if the mean AUC over the primary test sets rises from run 1 to run 2, with the 95% interval of the paired difference above zero. If it does not, v2 keeps change A with the v1 detector, and the final model is trained without MixStyle.
3. **The confirmatory claim** is the sensitivity and specificity with intervals on Bowen and Uganda, set against the WHO Level 1 detection standard of 90%. The result is reported whether or not it reaches that standard.

Paired differences resample the same units for both arms. Thresholds, rules and criteria above are not changed after any v2 result is seen; any later analysis is labelled exploratory.

## 7. Amendment: outcome of change A and change C

**Change A did not meet its criterion.** Rescored under change A, the v1 models lost specificity on every primary test set: NM-AIST specificity fell from 0.25 to 0.63 under the v1 rule to 0.06 to 0.14 in the three folds that detect on NM-AIST, Colombia from 0.50 to 0.08, and NLM stayed at 0.00. The false parasite rate measured on blank validation fields (0.03 to 0.08 per white blood cell) does not carry to a new site, so the blank limit falls too low there. Change A is therefore not adopted; the v1 rule remains the slide decision, and change B is judged under both rules. Change A's numbers are reported.

**Finding behind change C.** An exploratory look at NM-AIST, after the result above, showed that the predicted white blood cell count of a photograph alone separates infected from uninfected NM-AIST photographs (AUC 0.94 in the fold without Shaka), and that NM-AIST photographs are taken at about five times the magnification of every training source: white blood cells span about 500 px against medians of 80 to 136 px on the validation sources. The detector, which works at the native resolution it was trained on, is shown objects it has never seen at that size. NM-AIST results of v1 measure this mismatch as much as a new site.

**Change C: site scale calibration, using no labels.** A clinic's microscope and camera fix the magnification, so scale is calibrated once per site from white blood cells, the cells a microscopist uses as a size reference.

1. Reference: for the fold model, the median side (square root of box area) of predicted white blood cells at its white blood cell threshold, per validation source; the validated range [lo, hi] spans the smallest and largest of these medians, and the target is their geometric mean.
2. Probe: 32 unlabelled images of the new site, spread evenly over its image list as for batch-norm statistics, are predicted at factors f = 2^(−k/2), k = 0 to 8 (1 down to 1/16). At each f, m(f) is the median side of the predicted white blood cells in resized pixels and n(f) their number.
3. Choice: if n(1) ≥ 20 and m(1) lies within [lo / 1.25, hi × 1.25], f = 1 and the site is left unchanged. Otherwise f is the factor with n(f) ≥ 20 whose m(f) lies closest to the target on a log scale; if none has 20 white blood cells, f = 1 and the site is flagged.
4. Every image of the site is then predicted after resizing by f, and boxes are mapped back to the original pixels.

Change C applies to every held-out and test-only source of every fold, with the v1 and v2 models. Because NM-AIST motivated it, its NM-AIST results are labelled exploratory; Bowen and Uganda, not yet scored, remain the confirmatory test of the full recipe, which is v1 or v2 training (by criterion 2), the v1 slide rule, and change C.

**Known limitation of change C.** One factor serves a whole site, which assumes one camera setting per site. NM-AIST holds photographs at two resolutions, 2064 at 3840 × 2160 and 146 at 1640 × 922, and one factor rescales the smaller ones wrongly. The procedure above is applied unchanged; the phone app ties a calibration to the photo size of its probe fields and flags photographs of another size.

## 8. Amendment: Bowen smear type selection

This amendment was made before any model had predicted a Bowen image.

Bowen does not record whether an image shows a thick or a thin film, so smear type is marked by people on a blinded review page that hides the infection status. Two lay reviewers marked all 702 images independently and agreed no better than chance (Cohen's kappa 0.02), so "thick images agreed by both reviewers" would select images close to at random. A nurse then marked the same 702 images on the same page.

**Rule.** The nurse is the reference reader. An image enters the Bowen confirmatory set when the nurse marks it thick and at least one of the two other reviewers also marks it thick. Every other image is left out. Infection status still comes from the publisher's folders, as in section 1.

**Result of the rule.** 474 images enter the set, 219 infected and 255 uninfected. Agreement with the nurse was slight for one reviewer (kappa 0.20) and at chance for the other (kappa 0.02); the pairwise figures are produced by `tools/bowen_agreement.py`. Because smear type rests mainly on one reader, Bowen results are reported with this limitation stated.

## 9. Amendment: computing criterion 2

This amendment was made before any run 2 model had been scored.

Criterion 2 of section 6 does not say how NM-AIST, scored by all four fold models, enters the mean. Each primary set has equal weight: NLM held out, Colombia held out, and NM-AIST as the mean AUC of the four fold models. The paired interval comes from 2000 resamples of each set's units, one draw per set shared by both runs and every fold model. Criterion 2 is judged on predictions at the original scale, as specified before change C, under the v1 rule and under rule v2. `tools/criterion2.py` computes it.
