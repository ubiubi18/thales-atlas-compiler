#!/usr/bin/env bash
# Run in a private working directory, with kit -> arm-atlas and ref -> qwen-pi.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
mkdir -p bin raw
if [[ $(uname) = Linux ]]; then export LD_LIBRARY_PATH="$PWD/lib"; fi
case "${1:-}" in
    aj|ak|al)
        python3 - <<'PY'
from pathlib import Path
import hashlib
h=hashlib.sha256()
with Path("compact.gguf").open("rb") as f:
    for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
if h.hexdigest()!="7ae21aae2c78d694f09d062935c9907e25e9da45c77a27840226e204686cb68d":
    raise ValueError('This protocol uses the pinned compact GGUF.')
PY
        ;;
esac
case "${1:-}" in
  aj)
    bash kit/code/build.sh aj
    bin/aj >raw/aj.csv 2>raw/aj.info
    bash kit/code/build.sh live
    cp bin/live bin/stock
    python3 kit/code/live.py stock >raw/aj-live.csv
    bash kit/code/build.sh kv
    bin/kv >raw/aj-kv.csv
    bash kit/code/build.sh lookup
    bin/lookup >raw/aj-lookup.csv
    ;;
  ak)
    if [[ $(uname) = Darwin ]]; then bash kit/code/mac_backend.sh; fi
    bash kit/code/build.sh ak
    bin/ak >raw/ak-train.csv
    pick=$(python3 kit/code/choose_kernel.py raw/ak-train.csv)
    bin/ak "$pick" >raw/ak-eval.csv
    bash kit/code/ak_live.sh
    if [[ $(uname) = Darwin && "$pick" = sdot ]]; then
        bash kit/code/mac_long.sh
    fi
    ;;
  al)
    if [[ $(uname) = Darwin ]]; then
        bash kit/code/build.sh occupancy
        bin/occupancy >raw/al-occupancy.csv
    fi
    bash kit/code/build.sh al
    bin/al >raw/al.csv
    bash kit/code/batch_backend.sh
    bash kit/code/batch.sh >raw/al-batch.csv
    if [[ $(uname) = Darwin ]]; then
        (cd batch && bin/batch --default32)>raw/al-default32.csv
    fi
    bash kit/code/batch.sh --greedy >raw/al-greedy.csv
    ;;
  an-train)
    python3 kit/code/an_train.py check
    python3 kit/code/an_train.py train
    python3 kit/code/an_train.py score
    python3 kit/code/an_usage.py
    python3 kit/code/an_quant.py
    python3 kit/code/an_group16.py
    ;;
  an)
    bash kit/code/tiny.sh an_eval
    ;;
  *) echo "Choose a documented stage." >&2; exit 2 ;;
esac
