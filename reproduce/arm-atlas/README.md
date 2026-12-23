# ARM inference and projection reuse on the Pi 4 and M1 Max

[Run locally](LOCAL.md) · [ULX3S validation](BOARD.md) · [Activation reuse and host transfers](FEEDBACK.md) · [Reproduce](REPRODUCE.md) · [Code](code/) · [Raw trials and summaries](results/) · [Attribution and licenses](NOTICE.md)

**Two kinds of reuse helped on the CPUs.** For independent requests ready together, [AU](AU.md) shares unpacked weights across inputs. For consecutive questions with identical opening tokens, [AU2](AU2.md#consecutive-prompts) can keep the earlier prefix. The [direction lookup](AL.md) lost to direct integer arithmetic on the two Qwen3 matrices tested. The CPU benefit survives without that lookup.

All Qwen3 tests used the same 349,791,712-byte [compact Qwen3-0.6B-Base](../qwen-pi/compact/README.md) with two CPU threads for the main comparisons. AU2 also measures higher thread counts separately. The Pi 4 was a shared machine. We used the M1 Max CPU with GPU layers disabled. The separate AR study uses the physical M1 Max GPU for small byte models. FPGA results come from simulations and routing estimates.

[AU2 · CPU scheduling](AU2.md) · [AS2 · Equal-size models](AS2.md) · [AR · Metal](AR.md) · [AU · CPU cache](AU.md) · [AS · Learned sharing](AS.md) · [AJ · Memory and arithmetic](AJ.md) · [AK · Kernel selection](AK.md) · [AL · Shared decoding](AL.md) · [AN · Training](AN.md) · [AM · FPGA simulation](AM.md)

The [offline runner](LOCAL.md) accepts one to eight prompts, different output limits and repeated groups. It uses the shared CPU path by default. The earlier within-batch prefix experiment changed some generated tokens. AU2 has a separate opt-in mode for consecutive single prompts.

## AU2 · Qwen3 scheduling and prompt reuse

**Reusing a prefix saved time on related questions.** On the same [AU2 worker](AU2.md#consecutive-prompts), retaining 40 of 70 positions cut three short requests from 7.55 to 5.08 seconds on the Pi and 559 to 399 ms on the Mac. Unrelated requests skipped zero positions. The reference checks matched stock on all sampled logits.

For eight independent prompts at two threads, switching from AU to AU2 took aggregate decode throughput from 146.87 to 175.85 tokens/s on the M1 Max and 12.34 to 12.50 on the Pi 4. Including the prompts, paired throughput improved by 13.9% and 1.2% respectively. [Build the worker](AU2.md#build-and-run).

The [Cortex-A72 follow-up](AU2-A72.md) raised the eight-request median on Pi 4 from 12.31 to 13.58 aggregate tokens/s at two threads and from 13.86 to 15.83 at three in a separate comparison against AU. It uses an optional build of the same worker.

## AS2 · Same-size Q3 comparison

At **67,996 bytes** the [plain four-bit control](results/as2-output.csv) was fastest on both hosts. It reached 48.76% next-byte accuracy against 48.77% for [Atlas4](AS2.md) and 47.67% for Q3. The four-bit layouts also moved bits out of other tables. Atlas4 beat Q3 in all 60 matched timings per host using eight-bit inputs, but that comparison cannot isolate a benefit from rotations. [Reproduce AS2](AS2-REPRODUCE.md).

## AR · Metal projection reuse

[Ten trained networks](AR.md) used 35.56% fewer parameter-buffer bytes with shared projections. The fastest conventional path selected on validation still won both generation workloads in the aggregate. Comparing only to Metal Performance Shaders would have overstated the benefit.

## AU · Qwen3 vocabulary reuse

| Host | Requests | Stock | Earlier shared | Cache | Paired improvement over earlier shared |
|---|---:|---:|---:|---:|---:|
| Pi 4 | 4 | 7.04 | 9.47 | **11.85** | 23.5% |
| Pi 4 | 8 | 7.41 | 10.16 | **11.91** | 16.6% |
| M1 Max | 4 | 83.96 | 106.77 | **126.16** | 18.1% |
| M1 Max | 8 | 87.50 | 117.34 | **145.22** | 23.9% |

These are median aggregate decode tokens/s for two CPU threads, 12 tokens per request and a fixed context. The last column uses eight paired time ratios per row. The [AU report](AU.md) gives the one-request case, warm group latencies, memory measurements and a control that isolates multi-input reuse. [Build the optional cache worker](AU.md#build-and-run-locally).

## AS · Learned sharing

[Forty trained models](AS.md) compare projection choices and conventional quantizers on five matched seeds. Learned projections improved on fixed Thales axes in all five comparisons. At **67,996 bytes** per file, ordinary three-bit rows scored 2.60746 bits per byte against 2.62159 for learned projections. Lower is better. In the [interleaved CPU replay](AS.md#interleaved-comparison-at-67996-bytes), the tuned projection path was 3.7% faster than rearranged Q3 on the Pi and 1.4% slower on the Mac. The [lossless Qwen3 trial](AS.md#lossless-reuse-on-qwen3) found that decoding a learned pair dictionary cost much more time than direct reuse of the Q5_K vocabulary.

## AL · Four independent greedy completions

| Host | Stock CPU | Same loop, one input at a time | Share across inputs | Paired speedup over stock | Paired speedup from sharing alone |
|---|---:|---:|---:|---:|---:|
| Raspberry Pi 4 | 6.44 | 7.82 | **8.02** | **1.228×** | 1.029× |
| Apple M1 Max | 83.12 | 94.24 | **106.06** | **1.276×** | 1.124× |

Rates are median aggregate decode tokens/s. The speed ratios are geometric means of matched times. Four different prompts each generated 16 tokens, with 15 subsequent steps per sequence after the first token. The shared path won all six comparisons with stock on each host. Against the one-input control it won six on the Mac and three on the Pi. The Pi gain from sharing alone is inconclusive.

Whole request time including the common prefill fell from a median 13.60 to 11.79 seconds on the Pi and 930 to 773 ms on the Mac. All 9,723,904 checked logit values per alternative matched stock byte for byte on each machine in the verification run. Timed runs compared all generated token IDs. These checks cover the sampled inputs and executions of this quantized checkpoint.

![Batch throughput on the Pi and Mac](results/batch.svg)

The chart uses a separate three-step teacher-forced benchmark. On the Mac the default BLAS path takes over at 32 inputs and beats the experimental CPU path. The Pi showed a throughput plateau beyond eight inputs. Its shared step duration rose from 0.41 seconds at batch four to 3.05 seconds at 32. Batching increases total capacity while individual users may wait longer. For interactive use, try four inputs first.

[Batch methods, exact directions and limits](AL.md) · [Four-prompt demo](REPRODUCE.md#al) · [Greedy data](results/al-greedy.csv) · [Paired uncertainty](results/al-greedy-paired.csv) · [Batch data](results/al-summary.csv)

## AJ · How far are we from the measured limits?

| Host, two threads | Sustained read GB/s | Integer primitive GOP/s | Estimated tokens/s | Stock decode tokens/s | Measured / estimate |
|---|---:|---:|---:|---:|---:|
| Pi 4 | 2.97 | 56.67 | 8.64 | 5.98 | 69.2% |
| M1 Max | 65.75 | 521.57 | 191.36 | 68.47 | 35.8% |

The empirical estimate combines a 192 MiB read reduction with a count of the 197 matrix payloads traversed once per new token. The bandwidth term was lower than the integer term on both devices. Real inference includes additional instructions and memory traffic. The ratio has no direct equivalence to a published hardware roofline. Hardware cache counters were unavailable, so we measured a sweep of working-set sizes instead. Each retained token adds 112 KiB of key/value data. For the short prompts, an idealized cache read and update increase logical traffic by 0.85%.

[Ceiling assumptions and lookup control](AJ.md) · [Measurements](results/aj-summary.csv) · [Context sensitivity](results/aj-cache.csv)

## AK · Choosing a kernel from measured feedback

| Host | Stock | Earlier kernel | New candidate | Recommendation |
|---|---:|---:|---:|---|
| Pi 4 | 6.07 | **6.74** | 6.70 | Keep the prior AG path for one stream |
| M1 Max | 74.25 | 67.31 | **77.15** | Use the SDOT candidate in the matched CPU build |

The table shows median decode tokens/s for 12 short requests per path. Runners reproduced all 4,861,952 logits checked per host against the corresponding stock runner. We screened nine implementations on the Pi and thirteen on the Mac. On the two confirmation matrices, the selected candidate gained 1.7% on the Pi and 35.9% on the Mac relative to the prior AG version. Only a portion carried through to the complete model.

On a separate Mac run with an 80-token prompt and 96 generated IDs, the selected path delivered 70.65 tokens/s against 68.46 for the matched stock build and 63.07 for the release binary. The paired speedup over matched stock was **2.72%**. The 13.04% gain versus the release also includes the change in build. All 14,585,856 checked logits matched.

[Selection method and validation](AK.md) · [Paired comparisons](results/ak-paired.csv) · [Longer control](results/ak-long.csv)

## AN · Can training make direction sharing useful?

We trained 30 small causal byte transformers on WikiText-2 raw. Each design used the same five seeds and sample orders. Test scores are means on 1,291,968 held-out byte predictions per model. Lower bits per byte is better. File sizes include the embeddings, gains, direction metadata and all other weights.

| Design | Model bytes | Test bits per byte |
|---|---:|---:|
| Dense FP32 | 345,372 | 2.5720 |
| Dense with row Q8 | 152,348 | 2.5723 |
| Dense with row Q4 | 119,580 | 2.6938 |
| Dense with group-of-16 Q4 | **124,188** | **2.6499** |
| Thales, two directions per tile, Q8 coefficients | 124,252 | 2.6856 |
| Evenly spaced, two directions per tile, Q8 coefficients | 124,252 | 2.6896 |

The shared frame brought local use of each active projection from 2.27 to 8.00 outputs on average. Training with eight fixed Thales axes beat projecting a trained dense model onto the same axes, 2.6823 versus 2.7147 bits per byte. The comparison with evenly spaced axes was inconclusive.

A stronger Q4 control changed our conclusion. The two-direction model beat the initial row Q4 control in four of five seeds. The follow-up group Q4 file was 64 bytes smaller and scored better in **all five**. The two-direction FP32 implementation also reached only 74.8% of its own pre-expanded CPU speed on the Pi and 94.5% on the Mac. Sharing more projections was insufficient to offset selection and packing costs.

[Training and controls](AN.md) · [All 16 variants](results/an-summary.csv) · [Paired seed results](results/an-paired.csv) · [Native CPU execution](results/an-runtime.csv)

## AM · A 16-output accelerator in simulation

We built seven arithmetic tiles and four memory-backed designs, then revised the scale pipeline in all four. The Pi and Mac simulations each checked **163,328 integer outputs**, including the arithmetic edge cases. Synthesis and routing ran on the Mac. The numbers below are median **estimates** from three ECP5 placements per design. There were no physical FPGA measurements.

| Revised design | Multipliers | RAM blocks | Estimated MHz | Cycles for eight maps | Test bits per byte |
|---|---:|---:|---:|---:|---:|
| Dense Q8 | 36 | 30 | 109.84 | 2,065 | 2.5731 |
| Packed group Q4 | **18** | 19 | 111.14 | 2,066 | 2.6507 |
| Thales 17 | 24 | **18** | **121.95** | 2,068 | 2.6864 |
| Even 17 | 24 | **18** | 118.02 | 2,068 | 2.6904 |

The 17-bit projection retained almost all of the wide variant’s quality. Pipelining the scale calculation raised the Thales timing estimate from 60.11 to 121.95 MHz without changing the integer outputs. At a common clock of 100 MHz the Thales replay takes 20.68 microseconds and packed Q4 takes 20.66. The estimated gain depends on being able to run the design at its higher clock. The evenly spaced control uses the same multiplier and RAM counts. The small timing difference between the two frame tables needs more evidence.

**Practical choice.** On the CPUs, share unpacked weights when several requests are ready. For the tiny trained models, grouped Q4 is the stronger quality choice at about 124 KB. In the simulated hardware, the directional design saves one RAM block at a cost of six more multipliers compared with packed Q4. The replay covers the eight linear matrices with inputs supplied to each one. The timing excludes attention, nonlinearities and host transport.

[Circuit, units and limitations](AM.md) · [Routing and quality](results/am-pipe-summary.csv) · [All placement results](results/m1/am-pipe-routes.csv) · [Offline audit](REPRODUCE.md#audit-the-archived-data-without-downloading-a-model)

## Follow-up · What happens when outputs must travel back?

The [closed-loop simulation](FEEDBACK.md) passes actual computed activations through all eight maps, then feeds predictions back as inputs. A small input buffer replays each vector across output tiles. For models with one fixed scale per row, the CPU can apply it after receiving the integer sum. These changes reduce the Thales payload from **9,248 to 4,000 bytes** per position.

In the 8-bit-per-direction link model, the Thales design went from 6,112 to 4,096 clocks including the return transfer. Evenly spaced directions reached the same count. Dense Q8 took 3,372 clocks. These figures exclude host computation and physical I/O. The [measured CPU costs](results/receiver-host.csv) and [modeled transfers](results/receiver-links.csv) are reported separately.

[Verification and limitations](FEEDBACK.md) · [Reproduce the follow-up](FEEDBACK-REPRODUCE.md)

## Board interface · ULX3S 85F

[Pin simulation and full device builds](BOARD.md) extend the Thales path through a serial port. Including frame overhead, one pass through the eight matrices fell from 9,392 to 4,144 bytes. A 25 MHz clock and 1 Mbaud serial line give simulated times of 94.22 and 41.66 ms per position. The core itself went from 2,208 to 2,176 clocks. These figures describe a tiny byte model. Physical board timing is still open.

[Reproduce the simulation](BOARD-BUILD.md) · [Loader compatibility](BOARD-LOADERS.md) · [Physical checkout](BOARD-TEST.md) · [Raw routing data](results/m1/board-routes.csv)

## Lossless return packing

The [activation study](RESONANCE.md) found that one signed width per 16 results saved 13.70% of traffic across five Thales seeds. Reusing earlier results saved a little more. A [fourth ULX3S image](PACKED.md) implements plain packing without history. In the 64-position model run, the simulator returned the same integers and logits in 35.97 ms per position. [Reproduce the study and build](RESONANCE-REPRODUCE.md).
