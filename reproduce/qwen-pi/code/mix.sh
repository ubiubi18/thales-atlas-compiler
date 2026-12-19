#!/bin/bash
set -euo pipefail
lib/llama-quantize --tensor-type 'token_embd=q4_k' --tensor-type 'ffn_down=q6_k' \
    --tensor-type 'attn_v=q6_k' --tensor-type 'blk\.(0|1|26|27)\.attn_(k|q)\.weight=q8_0' \
    original.gguf mix.gguf Q4_K 4
