# BA–BC · Which shortcuts survive a full language model?

**For prediction quality, start with [joint rounding](bb/). For time to a complete CPU reply, start with [verified guesses](bc/).** The draft delayed the first token. The [vocabulary test](ba/) measures only one stage, and its filter sometimes misses the draft’s first choice. The three experiments used an Apple M1 Max and a Raspberry Pi 4B.

| Experiment | Question | Main finding |
|---|---|---|
| [BA · Learning directions](ba/) | Can we preserve the full TinyStories draft’s first choice while scoring fewer rows? | A learned filter kept 12,255 of 12,288 choices. In the optimized build it scored the supplied states faster than a calibrated list. The file grew from 1.20 to 2.22 MB. |
| [BB · Cross-channel Q4 rounding](bb/) | Can quantization errors cancel on previously unseen activations? | Full Qwen3-0.6B-Base perplexity fell from 34.25 to 32.16 on the confirmation panel at 337,236,640 bytes. Matched evenly spaced rotations were close. |
| [BC · Speculative Qwen3 decoding](bc/) | Does the [8 KiB index](../av-az/ay/) transfer to a vocabulary with 151,936 rows? | On the second panel the compact predictor and index raised throughput 14.6% on the Pi CPU and 11.1% on the Mac CPU. All 640 output tokens matched the greedy target on each CPU. Asynchronous greedy was fastest on Metal. |

## What carries over

BA builds on the [AW and AY draft](../av-az/ay/). It measures an isolated vocabulary operation. The projection files themselves exceed 8 KiB. BB uses the [AX four-bit conversion](../av-az/ax/) and tests its matrix rounding independently. BC uses BB’s corrected transformer and tied vocabulary. A learned predictor proposes one next token. A causal, two-position pass through the full model verifies it. Only the vocabulary index occupies 8 KiB. The smaller predictor and index together occupy **947,220 bytes** before the 12-byte policy file.

The [earlier tensor-product comparison](../av-az/geometry.md) motivated questions about complementary projections and cancellation. The successful rounding step uses covariance and discrete coordinate descent. The inference improvement comes from reducing draft vocabulary work and sharing weight reads. These experiments provide no evidence that one geometric construction uniquely explains the results.

## Reproduction and scope

* Follow [BA](ba/REPRODUCE.md), [BB](bb/REPRODUCE.md) or [BC](bc/REPRODUCE.md) from this checkout. Numerical summaries and individual timing trials are included in each study. Input digests identify the frozen files used across devices.
* CPU trials are single-threaded. M1 Max Metal trials are separate. Shared workloads, short windows, one language-model checkpoint per task and greedy decoding limit generalization. Check the per-study paired comparisons and memory costs before choosing a variant.
* Original code uses the [repository MIT license](../../LICENSE). See the [BA](ba/NOTICE.md), [BB](bb/NOTICE.md) and [BC](bc/NOTICE.md) notices for third-party terms and credits. The repository contains no trained weights, vocabulary IDs, private prompts, generated passages or hidden-state arrays for these studies.
