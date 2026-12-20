# Local inference on the Pi 4 and M1 Max

**The clearest Pi 4 improvement came from verifying several draft tokens in one target pass.** On a small greedy-generation workload the target went from 5.99 to 10.78 verified tokens/s with a second model and an 8 KiB index. On the Mac a specialized Metal implementation sped up the calibrated four-bit model by 1.45× over its general-purpose rotation kernel. The experiments below isolate speed, storage and prediction quality. Their ratios come from different tasks and cannot be multiplied.

| Study | Question | Main observation |
|---|---|---|
| [AV · ARM kernels](av/) | Does a proposed fallback preserve the dot product? | A two-line candidate removed 9,216 errors above 0.0001 on each host. Separate batched kernel comparisons and unmodified llama-bench results give workload context. |
| [AW · Layer selection](aw/) | Where should a pair use an angle and a radius? | Choosing 21 of 42 inner matrices for polar codes gave 3.9507 versus 4.0026 perplexity for a strong scalar alternative. Both files occupy 7,895,567 bytes. The top-1 difference was inconclusive. |
| [AX · Qwen3 and ParoQuant](ax/) | Can we convert and run all 196 projections? | On 16,384 WikiText-2 targets, guided rotations cut perplexity from 34.511 to 30.378. Equally spaced angles gave 30.415. On the Mac an adjacent-pair Metal implementation achieved 150.03 tokens/s, below plain Q4. |
| [AY · Speculative generation](ay/) | Can the small draft reuse its input table? | A 4,096-ID index saved 1,196,056 bytes versus a separate Q8 shortlist. Across both panels every one of 5,120 speculative tokens on each device matched its own greedy target. |
| [AZ · Lossless loading](az/) | Can an existing TAB1 file load faster? | A 68-byte restart index and a smaller lookup table improved load speed over the original wrapper by 3.13× on the Pi and 6.59× on the Mac. The files saved 5.15% versus paired PTWM, which still loaded faster. |

**Where geometry helps.** Calibration can exploit the way errors from different channels cancel. In AX the evidence supports selecting which blocks rotate. It does not distinguish the Thales directions from the matched evenly spaced set. In AY an extra output table is optional, but the draft and verification step still cost time and space. [Why the tensor power example sharpens scores without changing the best axis](geometry.md) connects these tests with the [earlier resonance study](../arm-atlas/RESONANCE.md).

## Reproduce a result

Each study links its source, recorded trials, run instructions, limitations and third-party notices. Start with [AV’s arithmetic check](av/iq4/), [AW’s calibration and replication](aw/REPRODUCE.md), [AX’s full converter](ax/REPRODUCE.md), [AY’s target and draft](ay/REPRODUCE.md) or [AZ’s file loader](az/REPRODUCE.md). The geometry check below runs without dependencies or weights from the repository root.

```bash
python3 -B reproduce/av-az/power.py
```

Tests used a 64-bit Raspberry Pi 4B and an Apple M1 Max. AX’s GPU measurements were made on the Mac. Both machines ran the portable CPU path. The workloads are research implementations on shared hosts. No energy meter, Pi 5 or physical FPGA result is implied.

## Licensing

Original additions use the repository’s [MIT license](../../LICENSE). Third-party code and data remain subject to their own terms. See the [AV source and notices](av/), [AW](aw/NOTICE.md), [AX](ax/NOTICE.md), [AY](ay/NOTICE.md) and [AZ](az/NOTICE.md). This directory contains no model files, evaluation text or compiled binaries. The candidate changes are available for review here. They are independent of upstream release decisions.
