#!/usr/bin/env bash
# Download the public thick-smear datasets used for SmearSense phase one.
# Resumable: rerun after an interruption and curl continues each partial file.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
UA="Mozilla/5.0 (research data client)"
DV="https://dataverse.harvard.edu/api/access/datafile"

get() {  # get <dest dir> <file name> <url>
  mkdir -p "$ROOT/$1"
  echo "[$(date '+%F %T')] start $1/$2"
  for attempt in 1 2 3 4 5; do
    if curl -sS -L --fail -C - -A "$UA" --retry 3 --retry-delay 20 -o "$ROOT/$1/$2" "$3"; then
      echo "[$(date '+%F %T')] done  $1/$2 $(stat -c %s "$ROOT/$1/$2") bytes"; return 0
    fi
    echo "[$(date '+%F %T')] retry $attempt for $1/$2"; sleep 30
  done
  echo "[$(date '+%F %T')] FAILED $1/$2"
}

# NLM, Bangladesh: 150 P. falciparum patients, then 50 uninfected patients
get nlm_thick_pf ThickBloodSmears_150.zip "https://data.lhncbc.nlm.nih.gov/public/Malaria/Thick_Smears_150/ThickBloodSmears_150.zip"
get nlm_thick_uninfected NIH-NLM-ThickBloodSmearsU.zip "https://data.lhncbc.nlm.nih.gov/public/Malaria/NIH-NLM-ThickBloodSmearsU/NIH-NLM-ThickBloodSmearsU.zip"
get nlm_thick_uninfected ReadMe.docx "https://data.lhncbc.nlm.nih.gov/public/Malaria/NIH-NLM-ThickBloodSmearsU/ReadMe.docx"

# Lacuna, Uganda: thick and thin images (Dataverse VEADSE, version 3 files)
get lacuna_uganda "Thick and Thin Uganda.part1.rar" "$DV/7280280"
get lacuna_uganda "Thick and Thin Uganda.part2.rar" "$DV/7280279"
get lacuna_uganda DATASHEET_FOR_MALARIA_DATASETS-UGANDA.pdf "$DV/7225281"

# INS Colombia: 1,000 thick-smear fields from 100 slides (Zenodo 7484518)
get colombia_ins zenodo_7484518.zip "https://zenodo.org/api/records/7484518/files-archive"

# Lacuna, Ghana: thick images (Dataverse VEADSE, version 5 files)
get lacuna_ghana Thick_Ghana.part1.rar "$DV/10428487"
get lacuna_ghana Thick_Ghana.part2.rar "$DV/10428486"
get lacuna_ghana Thick_Ghana.part3.rar "$DV/10428485"
get lacuna_ghana DATASHEET_FOR_MALARIA_DATASETS-GHANA.pdf "$DV/7225282"

# NM-AIST, Tanzania: thick infected and uninfected (Dataverse O2WVWA)
get nmaist_tanzania Thick_Infected.zip "$DV/10577427"
get nmaist_tanzania Thick_Uninfected.zip "$DV/10577428"

echo "[$(date '+%F %T')] all downloads attempted"
