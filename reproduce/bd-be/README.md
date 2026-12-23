# BD and BE · Scaling the Qwen3 experiments

**At the same file size, correcting the body and shared vocabulary added 215 correct next tokens at 1.7B and 261 at 4B, each out of 32,768.** The largest gain followed the vocabulary correction. Evenly spaced angles finished close to the Thales angles. The CPU columns below compare decoding policies on each converted model. They cannot establish a speed gain from rounding.

| Qwen3 Base | Original atlas → corrected perplexity ↓ | Corrected Q4 | Indexed vs greedy on M1 CPU | Indexed vs greedy on Pi 4 |
|---|---:|---:|---:|---:|
| 1.7B | 24.20 → 22.82 | 971.24 MB | 1.094× | 1.039× |
| 4B | 18.11 → 17.21 | 2,268.86 MB | 1.111× | 1.172× |

The fastest 4B CPU draft reached 0.164 tokens/s on this 4 GB Pi, including storage reads. In a separate GPU comparison, the M1 Max Metal greedy stream reached 88.78 tokens/s at 4B. All tested Metal drafts ran slower than that stream at this size.

Perplexities cover 32,768 held-out next-token targets per model on WikiText-2. Decimal MB count the corrected safetensors weights. The paired speed ratios use elapsed time per request, including prefill. The indexed version adds a 256-unit Q4 predictor and an 8 KiB table. The Pi 4 measurements at 4B include deliberate paging of eight layers. Each CPU method must reproduce the greedy target of that same checkpoint on every timed continuation.

- [BD · Quality, code changes and model sizes](bd/) compares the atlas, evenly spaced and ordinary Q4 controls. The data support the shared vocabulary correction. Differences between the two angle grids remain small.
- [BE · Verified decoding, time and memory](be/) compares a copied suffix, wide and compact drafts, an indexed readout, full-vocabulary proposals and GPU baselines. It includes prompt-level timing, acceptance counts and paired intervals.

[Reproduce both experiments](REPRODUCE.md) · [Sources, rights and limitations](NOTICE.md) · [Earlier 0.6B experiments](../ba-bc/) · [All studies](../)

Keep the accuracy and timing questions separate. Matching the Q4 decoder preserves the result of that conversion. BF16 can still make different predictions. These experiments cover greedy decoding on short prompts. They do not measure conversational quality or power consumption.
