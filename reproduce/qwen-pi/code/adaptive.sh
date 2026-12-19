#!/bin/bash
# Keep the token table in Q4_K and reserve variable precision for transformer layers.
set -euo pipefail
mkdir -p results
exclude=q2_k,q3_k,q4_0,q4_1,q5_0,q5_1,q5_k,iq1_s,iq1_m,iq2_xxs,iq2_xs,iq2_s,iq3_xxs,iq3_s,iq4_xs,iq4_nl
lib/llama-imatrix -m original.gguf -f calibration.txt -o importance.gguf -ngl 99 -t 4 \
    -c 512 --chunks 32 --no-ppl --output-frequency 32
lib/llama-quantize --imatrix importance.gguf --tensor-type 'token_embd=q4_k' \
    --tensor-type 'ffn_down=q6_k' --tensor-type 'attn_v=q6_k' \
    --tensor-type 'blk\.(0|1|26|27)\.attn_(k|q)\.weight=q8_0' original.gguf calibrated.gguf Q4_K 4
lib/llama-quantize --imatrix importance.gguf --target-size 379000000b --target-scoring estimated \
    --target-exclude "$exclude" --tensor-type 'token_embd=q4_k' original.gguf auto.gguf Q4_K 6
for m in arm mix calibrated auto; do
    lib/llama-perplexity -m "$m.gguf" -f selection.txt -c 512 -b 512 -ub 512 -ngl 99 -t 4 \
        --no-warmup --chunks 24 >"$m.select.log" 2>&1
    grep 'Final estimate' "$m.select.log"
done
python3 code/choose_model.py
./mmlu auto.gguf >results/T-mmlu.csv
lib/llama-perplexity -m auto.gguf -f wiki.txt -c 512 -b 512 -ub 512 -ngl 99 -t 4 --no-warmup >auto.ppl.log 2>&1
grep -E 'perplexity: (tokenizing|calculating|tokenized)|Final estimate' auto.ppl.log |cut -c1-220 >results/T-auto-ppl.txt
