#!/usr/bin/env bash
set -euo pipefail

# Run from the project root after installing requirements.txt.
# DVC tracks train.csv and later.csv; holdout_features.csv remains in Git as
# required by the MP174 handbook. The local remote is for this machine only.
command -v dvc >/dev/null || { echo 'DVC is missing. Run: python -m pip install -r requirements.txt'; exit 1; }
if [ ! -d .dvc ]; then dvc init; fi
mkdir -p ../mp174-dvc-storage
if ! dvc remote list | grep -q '^localstore'; then
  dvc remote add -d localstore ../mp174-dvc-storage
fi
# Track only if pointer files do not already exist.
[ -f data/raw/train.csv.dvc ] || dvc add data/raw/train.csv
[ -f data/raw/later.csv.dvc ] || dvc add data/raw/later.csv
printf '\nDVC setup complete. Verify with:\n'
printf '  dvc status\n  cat data/raw/train.csv.dvc\n  cat data/raw/later.csv.dvc\n'
printf '\nNote: localstore is machine-local. Configure a shared, access-controlled remote\n'
printf 'only if your group has an approved storage location.\n'
