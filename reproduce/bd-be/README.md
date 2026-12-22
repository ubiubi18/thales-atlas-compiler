# BD and BE · Scaling the Qwen3 experiments

**The same-size Q4 conversions predicted more WikiText-2 tokens correctly at 1.7B and 4B.** The largest gain followed correction of the shared input and output vocabulary. Matched evenly spaced rotations finished close to both. The speed columns compare CPU decoding policies on each converted model. The GPU measurements are separate.

| Qwen3 Base | Original atlas → corrected perplexity ↓ | Corrected Q4 | Indexed vs greedy on M1 CPU | Indexed vs greedy on Pi 4 |
|---|---:|---:|---:|---:|
| 1.7B | 24.20 → 22.82 | 971.24 MB | 1.094× | 1.039× |
| 4B | 18.11 → 17.21 | 2,268.86 MB | 1.111× | 1.172× |

The fastest 4B CPU draft reached 0.164 tokens/s on this 4 GB Pi, including storage reads. For interactive use the M1 Max Metal greedy stream reached 88.78 tokens/s at 4B. All tested Metal drafts ran slower than that stream at this size.

Perplexities cover 32,768 held-out next-token targets per model on WikiText-2. Decimal MB count the corrected safetensors weights. The paired speed ratios use elapsed time per request, including prefill. The indexed version adds a 256-unit Q4 predictor and an 8 KiB table. The Pi 4 measurements at 4B include deliberate paging of eight layers. Each CPU method must reproduce the greedy target of that same checkpoint on every timed continuation.

- [BD · Quality, code changes and model sizes](bd/) compares the atlas, evenly spaced and ordinary Q4 controls. The data support the shared vocabulary correction. Differences between the two angle grids remain small.
- [BE · Verified decoding, time and memory](be/) compares a copied suffix, wide and compact drafts, an indexed readout, full-vocabulary proposals and GPU baselines. It includes prompt-level timing, acceptance counts and paired intervals.

[Reproduce both experiments](REPRODUCE.md) · [Sources, rights and limitations](NOTICE.md) · [Earlier 0.6B experiments](../ba-bc/) · [All studies](../)

Keep the accuracy and timing questions separate. Matching the Q4 decoder preserves the result of that conversion. BF16 can still make different predictions. These experiments cover greedy decoding on short prompts. They do not measure conversational quality or power consumption.
