# SmearSense methods

How the data are built, how the model will be validated, and the evidence behind each choice. Every number in the data section was read from the files themselves or from the publisher's record.

## 1. Data

### 1.1 Sources

| Key | Country and site | Capture | Labels | Role | Licence |
|---|---|---|---|---|---|
| `nlm_bangladesh` | Bangladesh, Chittagong Medical College Hospital | Smartphone at the eyepiece | Parasite circles, white blood cell points; 150 infected and 50 uninfected patients | Leave-one-source-out | NLM release, no licence named; treated as non-commercial |
| `lacuna_uganda` | Uganda, Kiruddu and Mulago hospitals | Smartphone in a 3D-printed adapter, phone model recorded | Boxes (lab's labelled release) | Leave-one-source-out | CC0 1.0 on the lab's release; CC BY 4.0 on Dataverse |
| `lacuna_ghana` | Ghana, Princess Marie Louise Children's Hospital | Phone camera at the microscope | Boxes, 3,045 images | Leave-one-source-out | CC BY 4.0 |
| `shaka_tanzania` | Tanzania, Benjamin Mkapa Hospital | iPhone 6s on an Olympus microscope, 750 px tiles | Boxes, 5,453 tiles from 611 photographs, 40 patients | Leave-one-source-out | CC BY 4.0 |
| `colombia_ins` | Colombia, Instituto Nacional de Salud | Zeiss Axio Scope A1 camera, 100x objective | Boxes, 1,000 fields from 100 slides | Leave-one-source-out | CC BY 4.0 |
| `bowen_nigeria` | Nigeria, Bowen University (Iwo, PH and WHO slide sets) | Not stated; mostly 1920 x 1080 | 702 unique images, 351 from positive and 351 from negative folders | Test only, per image | CC BY 4.0 |
| `nmaist_tanzania` | Tanzania, five health centres in Tanga | 4K camera on a compound microscope | Smear status only, 2,210 thick images | Test only | CC0 1.0 |
| `ucl_ibadan` | Nigeria, University College Hospital Ibadan | Microscope camera, 100x oil | Slide-level counts | Test only, research use | CC BY-NC-SA 4.0 |

Citations and download addresses are in `smearsense/sources.py`. The Colombian set adds a different continent, microscope camera and species mix, which makes it the hardest unseen site.

### 1.2 Provenance

1. Each file is downloaded from its publisher (Harvard Dataverse, Zenodo, NLM, Mendeley Data, UCL figshare, Hugging Face), never from a third-party mirror.
2. Each file is checked against the publisher's MD5 or SHA-256, or git's blob SHA-1 for small Hugging Face files. NLM publishes no checksum, so the SHA-256 of the first download is fixed in the registry and later downloads must match it.
3. Images are copied unchanged. Each built source carries a report with input checksums, counts, licence, citation and code version, and an attribution file as CC BY requires.

### 1.3 Problems found in the public data, and how each is handled

| Problem | Evidence | Handling |
|---|---|---|
| The Dataverse copy of Lacuna Uganda has no labels | Both archive volumes contain empty `labels-yolo` folders; 7-Zip reports a complete two-volume archive | Labels come from the lab's own Hugging Face release, which needs access approval |
| Sources label in different image frames | Ghana labels fit the EXIF-rotated photo; NLM labels fit the stored pixels (largest x is 3,466 in a 3,024 px displayed width) | One rule: all boxes in the displayed frame, one loader that applies EXIF rotation, tested against PIL for all four rotations |
| NLM white blood cells are points without size | Label lines of type `Point` | Box taken from the stained nucleus under the point, by Otsu's threshold on colour saturation, as Yang et al. located white blood cells with Otsu thresholding; failures use the measured median size and are counted |
| Result of the white blood cell box recovery | 60,408 of 62,789 points (96.2%) segmented; 2,381 use the median box of 86 x 85 px; rendered samples show the boxes on the cells | Recovered boxes outline the nucleus while other sources box the whole cell, so white blood cells are also scored by centre distance |
| 53 NLM images of infected patients have no label file | Image and label lists compared | Excluded, since an unlabelled field cannot be assumed negative |
| Colombian stage codes differ from the count columns | Codes give 5,928 / 111 / 149; columns give 5,927 / 114 / 147; totals agree at 6,188 | Stage is metadata only; detection uses one parasite class |
| Colombian schizonts are coded `e` (esquizonte) | Code frequencies | Mapped explicitly; unknown codes stop the build |
| Shaka class names are inconsistent; one box is labelled "WBCPlasmodium trophozoite" | `output.json` categories | Names mapped by rule; the ambiguous box is kept but ignored in scoring |
| Shaka tiles overlap within a photograph and patient IDs are absent | `mapper.csv` | The photograph is the grouping unit |
| Ghana has no slide or patient ID | Archive contents | Each photograph is a group; the fold that holds out Ghana is unaffected |
| NM-AIST folders label the smear, not the field | Lufyagila et al., Data in Brief 2024 | Stored as smear status and scored per image |
| Some visible white blood cells in Shaka tiles carry no label | Seen in rendered samples; the rate is not yet measured | Shaka is not used to score parasite density, which depends on white blood cell counts; NLM (every white blood cell marked) and Colombia (leukocyte count per image) are |
| Bowen box labels are not a usable reference | 215 of 250 annotated images carry one box over most of the field; classes are undocumented and inconsistent; one box lies on a thin smear | Bowen is scored per image from its folder labels; the annotated images are not used |
| Bowen holds exact duplicates and some thin smears | 833 files, 702 unique by content, none in both folders; thin smear seen in rendering | Duplicates kept once. Smear type is marked on a page that hides the file name and folder and shuffles the order, so the infection label cannot sway the mark. The page first shows known thick and thin films from the NM-AIST thick and thin folders, with definitions from WHO MM-SOP-08 (a thin film is read where red cells lie side by side with minimal overlap). Two people mark independently; agreement is reported as Cohen's kappa, and an image is scored only when both call it thick |
| Ghana class numbers have no names file | Class 1 boxes are three times wider; rendering shows class 1 on white blood cells | Class 0 parasite, class 1 white blood cell |

## 2. Validation protocol

Fixed before any test image is scored.

1. **Leave one source out.** Each of the four box-labelled sources available now (Shaka, Colombia, Ghana, NLM) is held out in turn as the unseen site. Training, model choice and threshold setting use only the other three. Lacuna Uganda, once its labels are released to us, is scored by every fold model as a further site none of them has seen, and the final model is trained on all five. This is the leave-one-domain-out protocol used to evaluate domain generalisation (Gulrajani and Lopez-Paz, ICLR 2021). It matches the deployment question: how does the model do at a clinic it has never seen?
2. **Group-safe validation.** Within the training sources, 15% of groups (patients, slides or photographs) form the validation set. Assignment is by a hash of the group ID, so a group is never split and the split does not depend on file order. A check stops the run if any group appears on both sides.
3. **Test-only sets.** NM-AIST (Tanzania) and Bowen (Nigeria) are scored once per fold and never used for any choice. UCL Ibadan is scored only for research reporting, under its non-commercial licence.
4. **Uncertainty.** Confidence intervals come from the cluster bootstrap: resampling whole patients or slides with replacement (Field and Welsh, J R Stat Soc B 2007, 69:369-390), because fields from one slide are not independent.

## 3. Metrics

The targets are those WHO uses to grade microscopists in the external competence assessment. Level 1 requires at least 90% parasite detection and at least 50% of parasite counts within 25% of the reference count.

Every threshold is fitted on the validation groups of the training sources and applied unchanged to the held-out source and the test-only sets.

* **Object matching.** A detection matches an annotated object when its centre lies within half the object's size of the object's centre, greedily in order of score. Centre distance is used because NLM white blood cells were marked as points. A detection on an object flagged `ignore` counts neither way.
* **Score thresholds.** One per class, the value that maximises F1 on validation.
* **Slide call.** A slide (or patient, or photograph when no slide is recorded) is positive when its detected parasites per field reach a cut-off chosen on validation by Youden's J. The reference is positive when any of its fields holds an annotated parasite. Sensitivity, specificity and the area under the ROC curve of parasites per field are reported.
* **Quantitation.** Parasite density is estimated as in thick-film counting: parasites counted against white blood cells, multiplied by an assumed 8,000 white blood cells per microlitre (WHO malaria microscopy SOP MM-SOP-09). The share of slides whose estimate falls within 25% of the reference density is reported for NLM and Colombia, whose white blood cells are labelled in every field.
* **Test-only sets.** Bowen and NM-AIST carry smear status only, so each image is scored against the status of its smear. A field from an infected smear can hold no parasite, so sensitivity here is a lower bound.
* **Uncertainty.** 95% intervals by the cluster bootstrap over groups, 2,000 resamples. COCO average precision is reported as a point value for model development.

## 4. Model and training

| Choice | Detail | Source |
|---|---|---|
| Detector | DEIM with D-FINE, small size (10.2 M parameters), fine-tuned from the authors' COCO checkpoint; Apache 2.0. Model, loss and optimiser exactly as released | Huang et al., DEIM, CVPR 2025; Peng et al., D-FINE, arXiv 2410.13842 |
| No Ultralytics YOLO | Its AGPL-3.0 licence requires releasing the whole product's source or buying a licence | Ultralytics licensing page |
| Native-resolution windows | Parasites are 21 to 70 px across (5th to 95th percentile over all box-labelled sources) in photographs up to 4,032 x 3,024 px, so the detector sees 640 px windows at full resolution | Akyon et al., SAHI, ICIP 2022 (MIT licence) |
| No rescaling between sources | Median parasite size is 37 to 49 px in every source, all imaged at 100x oil; scale varies only by a random factor of 0.8 to 1.2 | Measured; scaling range from Tellez et al. 2019 |
| Source-balanced sampling | Each training window comes from a source chosen with equal probability, so the largest source does not dominate | DomainBed builds each minibatch from equal shares of every training domain (Gulrajani and Lopez-Paz, ICLR 2021) |
| Windows placed on objects | Three windows in four are placed on a random annotated object, the rest anywhere, so empty background and uninfected fields stay in training | |
| Mosaic at native scale, cached | DEIM's dense one-to-one matching needs many targets per image, which it gets from mosaic; its mosaic shrinks images, so here four unscaled quarter windows are combined, three of them from a cache of recent samples to avoid decoding more photographs | Huang et al. 2025; cached mosaic of RTMDet (Lyu et al., arXiv 2212.07784) |
| Colour, blur and orientation augmentation | Brightness ratio 0.65 to 1.35, contrast 0.5 to 1.5, hue and saturation within plus or minus 0.1 (HSV-light), 90 degree rotations and mirroring. The HED variant is not used because its stain matrix is for H&E, not Giemsa. Blur and noise ranges were set by visual check, as in the source | Tellez et al., Medical Image Analysis 2019, section 3.1 |
| Schedule | DEIM's base schedule: 58 epochs, mosaic and mixup from epoch 4 to 29, flat learning rate to epoch 29, no augmentation in the last 8; an epoch is a fixed number of sampled windows | DEIM configs/base/deim.yml |
| Warmup and weight averaging | DEIM counts its learning-rate warmup (2,000 iterations) and the averaging window of its exponential moving average of weights (decay 0.9999, about 10,000 updates) in iterations of a COCO epoch of 3,696 batches. Our epochs are much shorter, and a 10,000-update window would be longer than the whole run, so both are rescaled to last the same number of epochs as in DEIM. DEIM sets the averaging decay once when the model is built, so this value holds for the whole run | DEIM configs and `engine/optim/ema.py`; weight averaging as in timm's ModelEMA |
| Batch and learning rate | 8 windows per GPU; DEIM's learning rates for a batch of 32 scaled linearly | Goyal et al., arXiv 1706.02677 |
| Checkpoint choice | COCO average precision on fixed validation tiles from the training sources only | Training-domain validation, Gulrajani and Lopez-Paz 2021 |
| Whole-photograph inference | 640 px tiles with 20% overlap, per-class merging by non-maximum suppression at IoU 0.5, as SAHI does when low scores are kept; smaller tiles padded, not stretched | SAHI source: `get_sliced_prediction` defaults |
| Batch-norm statistics re-estimated on unlabelled images from a new site | Reported beside the unadapted result | Schneider et al., NeurIPS 2020 |
| Temperature scaling of slide confidence | One parameter fitted on the validation slides, applied to the log ratio of the slide's parasite count to the count its cut-off implies (half added to both counts). The ratio is 1 at the cut-off, so calibration changes neither the call nor the ranking. Expected calibration error (10 bins) and Brier score reported per source | Guo et al., ICML 2017; Platt 1999 |
| Referral threshold by conformal risk control | A slide goes to a microscopist when the confidence in its call is below a threshold. The threshold is the lowest that keeps the bound on infected slides called negative and not referred at or below 10% on the infected validation slides, matching the 90% detection floor of WHO Level 1. The bound holds for slides like the validation slides; on each unseen site the realised rate and the referral rate are reported | Angelopoulos et al., ICLR 2024; WHO malaria microscopy quality assurance manual |

DEIM is used unmodified at a fixed commit. The SmearSense datasets and augmentations register into its configuration system from outside (`smearsense/deim_plugin.py`), with one compatibility alias for torchvision versions that renamed two transform methods.

## 5. Compute

Training runs on Kaggle GPUs (two T4s). Data are built once in CPU notebooks with internet access, and the training notebooks read those outputs. Each source's images are kept in one uncompressed zip, read member by member without unpacking. Measured on two T4s, one batch of 16 windows takes about 2 s, so a fold of 58 epochs of 2,000 windows trains in about 4.5 hours; whole-photograph prediction then takes one to three hours depending on the size of the held-out source, split between the two GPUs. Kaggle sessions are reported to last at most 12 hours and to save up to 20 GB of output; the weekly GPU allowance varies and is shown on each account's settings page, so every training run saves its last checkpoint each epoch and can resume from it. Each fold's notebook trains, selects its checkpoint, and saves detections for the validation, held-out and test-only images; scoring then runs on a CPU from those files.
