#!/usr/bin/env bash
# Run the experiments one by one. Each one changes a single setting, then everything is put back.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -n "$(git status --porcelain)" ]; then
    echo "Commit your changes first: this script resets the tracked files." >&2
    exit 1
fi

reset() {
    git restore --staged --worktree .
    dvc checkout --quiet
}
trap reset EXIT

run() {
    dvc exp run --name "$1" --set-param "conf/$2.yaml:$3"
    reset
}

for c in 1 4 8 16; do run "C-$c" model/logreg "C=$c"; done
for a in 0.01 0.1 0.5; do run "alpha-$a" model/naive_bayes "alpha=$a"; done
run units-128 model/lstm units=128
run max-len-400 model/lstm max_len=400
run single-words config features.ngram_max=1
run stem config preprocess.method=stem
run no-lemma config preprocess.method=none

# Same settings on the first version of the data.
git restore --source data-v1 data/raw/bbc-text.csv.dvc
dvc pull --quiet data/raw/bbc-text.csv.dvc
dvc exp run --name data-v1
