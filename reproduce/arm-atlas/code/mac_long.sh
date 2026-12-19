#!/usr/bin/env bash
set -euo pipefail
[[ "$(uname)" == Darwin ]]
[[ "$(python3 kit/code/choose_kernel.py raw/ak-train.csv)" == sdot ]]
MATCHED=0 bash kit/code/build.sh long
cp bin/long bin/long-release
MATCHED=1 bash kit/code/build.sh long
cp bin/long bin/long-matched
MATCHED=1 bash kit/code/build.sh long -DCUSTOM_DOT -DATLAS_KIND=2 -DATLAS_DISTANCE=0 -DATLAS_TWO=0
cp bin/long bin/long-tuned
python3 kit/code/long.py release matched tuned >raw/ak-long.csv
