#!/bin/bash
set -euo pipefail
mkdir -p results
for m in mix arm pure; do
    ./mmlu "$m.gguf" >"results/S-$m.csv" 2>"$m.mmlu.log" || { tail -c 700 "$m.mmlu.log"; exit 1; }
    awk -F, -v model="$m" 'NR>1{s+=$3}END{if(NR!=1141)exit 1;print model,s,NR-1}' "results/S-$m.csv"
done
for m in mix arm pure; do
    lib/llama-perplexity -m "$m.gguf" -f wiki.txt -c 512 -b 512 -ub 512 -ngl 99 -t 4 --no-warmup >"$m.ppl.log" 2>&1 || { tail -c 500 "$m.ppl.log"; exit 1; }
    grep -E 'perplexity: (tokenizing|calculating|tokenized)|Final estimate' "$m.ppl.log" |cut -c1-220 >"results/S-$m-ppl.txt"
    grep 'Final estimate' "results/S-$m-ppl.txt"
done
