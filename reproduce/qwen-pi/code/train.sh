#!/bin/bash
set -euo pipefail
mkdir -p adapters results
fit() {
    ./train mix.gguf "$2" "$3" "adapters/$1.pte" >"results/$1-train.tsv"
    ./adapter mix.gguf "adapters/$1.pte" >"results/$1-mac.tsv"
    awk -F'\t' -v id="$1" '$1=="test"{c+=$8;l+=$9;n++}END{if(n!=32)exit 1;print id,n,c,l/n}' "results/$1-mac.tsv"
}
case "$1" in
    OP) fit O norm 1; fit P norm 3 ;;
    Q) for method in cartesian thales lens cart-lens; do fit "Q-$method" "$method" 3; done ;;
    *) exit 2 ;;
esac
