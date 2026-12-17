# SmearSense

Detection of malaria parasites and white blood cells in Giemsa-stained thick blood smears, built and validated for sites the model has never seen. Design and evidence: [docs/METHODS.md](docs/METHODS.md). Leave-one-source-out results: [docs/RESULTS.md](docs/RESULTS.md).

## Layout

| Path | Contents |
|---|---|
| `smearsense/sources.py` | Registry of public datasets: publisher URLs, checksums, licences, roles |
| `smearsense/fetch.py` | Verified, resumable downloads and safe unpacking |
| `smearsense/convert/` | One converter per source into the common format |
| `smearsense/schema.py` | Common COCO-style format with source, group and image label |
| `smearsense/imageio.py` | Image loading and the orientation rule shared by all sources |
| `smearsense/splits.py` | Leave-one-source-out folds and group-safe validation |
| `smearsense/build.py` | Fetch, verify, unpack, convert and write one source |
| `smearsense/store.py` | Read a built source from its image folder or images.zip |
| `smearsense/tiles.py` | Training windows and inference tiles with their boxes |
| `smearsense/deim_plugin.py` | Datasets and augmentations registered into DEIM |
| `smearsense/train_config.py`, `train_deim.py` | DEIM config for one fold, and the launcher |
| `smearsense/predict.py`, `evaluate.py` | Whole-photograph detection and per-fold predictions |
| `smearsense/score.py` | Thresholds from validation, metrics and bootstrap intervals |
| `kaggle/build_source.py` | Kaggle script that builds one source |
| `kaggle/train_fold.py` | Kaggle script that trains one fold and saves its predictions |
| `kaggle/score_folds.py` | Kaggle script that scores the predictions of finished folds |
| `tools/kaggle_push.py` | Uploads code and dependencies, starts the Kaggle build, training and scoring notebooks |
| `tools/summarize_folds.py` | Combines the fold scores into one table with the mean and range over folds |
| `tools/make_bowen_review.py` | Builds the blinded page on which a person marks Bowen smear type, with reference examples of known thick and thin films |
| `tools/bowen_agreement.py` | Combines independent Bowen reviews, reports Cohen's kappa and keeps a smear type when the reference reader and one other reviewer agree |
| `tests/` | Unit tests, plus checks against each publisher's stated counts |

## Run on Kaggle

One-time setup:

1. Verify your Kaggle account with a phone number (needed for internet access in notebooks).
2. Sign in the CLI with `kaggle auth login`, or create an API token at https://www.kaggle.com/settings/api and set it as `KAGGLE_API_TOKEN`.
3. Install the CLI: `pip install kaggle six`.
4. For the Uganda labels, request access to https://huggingface.co/datasets/MakAIHealthLab/malaria-datasets with a Hugging Face account. Once granted, create a read token and add it in Kaggle as a notebook secret named `HF_TOKEN`.

Build the data (CPU notebooks, internet on; no GPU time used):

```
python tools/kaggle_push.py code  --user <kaggle-username>
python tools/kaggle_push.py build --user <kaggle-username> shaka_tanzania colombia_ins lacuna_ghana nlm_bangladesh nmaist_tanzania
python tools/kaggle_push.py status --user <kaggle-username>
```

Each source becomes a private notebook `<user>/smearsense-data-<source>` whose output holds `annotations.json`, `images.zip`, `BUILD_REPORT.json` and `ATTRIBUTION.txt`. Training notebooks attach these outputs as inputs.

Train (GPU notebooks, two T4). DEIM at a fixed commit and its COCO checkpoint are uploaded once with their SHA-256; then one notebook per fold:

```
python tools/kaggle_push.py deps  --user <kaggle-username> --deim <DEIM clone> --ckpt deim_dfine_hgnetv2_s_coco_120e.pth
python tools/kaggle_push.py train --user <kaggle-username> --held-out colombia_ins --loso shaka_tanzania colombia_ins lacuna_ghana nlm_bangladesh
```

Each fold notebook writes DEIM's checkpoints, `RUN_INFO.json` and `predictions/`. If a fold stops early, Kaggle does not offer the failed notebook's output as an input, so download its `last.pth` and `best_stg1.pth`, upload them, and continue in a new notebook:

```
kaggle kernels output <user>/smearsense-train-fold-<source> -p resume --file-pattern "last.pth|best_stg1.pth"
python tools/kaggle_push.py resume-data --user <kaggle-username> --run fold-<source> --from resume/fold-<source>
python tools/kaggle_push.py train --user <kaggle-username> --held-out <source> --loso ... --resume-dataset
```

Score the finished folds in a CPU notebook (the densest sources need more memory than a laptop), then combine them:

```
python tools/kaggle_push.py score smearsense-train-fold-<a> smearsense-train-fold-<b> ... --user <kaggle-username> --loso ...
kaggle kernels output <user>/smearsense-score -p scores
python tools/summarize_folds.py scores/scores --out summary.json
```

A single fold can also be scored on any computer that holds the built sources' annotations.json files:

```
python -m smearsense.score --pred <fold>/predictions --roots data/built --out <fold>/scores.json
```

## Run locally

```
python -m venv .venv
.venv/Scripts/python -m pip install requests pillow numpy scipy pytest
.venv/Scripts/python -m smearsense.fetch --list
.venv/Scripts/python -m smearsense.build shaka_tanzania --work data --mode link
DEIM_ROOT=<DEIM clone> .venv/Scripts/python -m pytest -q tests
```

## Data status

| Source | Status |
|---|---|
| `shaka_tanzania` | Built: 5,453 tiles, 611 photographs, 21,797 parasite and 2,457 white blood cell boxes |
| `lacuna_ghana` | Built: 3,045 images, 360,883 parasite and 16,174 white blood cell boxes |
| `nlm_bangladesh` | Built: 2,971 images, 200 patients, 84,509 parasite and 62,789 white blood cell boxes (recovered from points) |
| `nmaist_tanzania` | Built: 2,210 images with smear status |
| `colombia_ins` | Converter checked against all published counts; the 1,000 images download in the Kaggle build |
| `lacuna_uganda` | Waiting for access to the lab's labelled release |
| `bowen_nigeria` | Built: 702 unique images (351 positive, 351 negative folders); smear type marked independently on `data/raw/bowen_nigeria/bowen_review.html` by a nurse (reference reader) and two other reviewers; `tools/bowen_agreement.py` combines their exports into `smearsense/convert/bowen_review.csv`, which the converter reads: 474 thick images, 219 infected and 255 uninfected |
| `ucl_ibadan` | Non-commercial licence; research testing only, built on request |

## Licences

Code dependencies are permissive (Apache 2.0, MIT, BSD). Each dataset keeps its own licence, recorded in its build output. The NLM set is treated as non-commercial until NLM confirms its terms, and UCL Ibadan is non-commercial.
