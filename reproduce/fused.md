# Fused MXFP4 scales

A 16-bit SIMD mask selects scale 2⁻⁷ or 2⁻⁶ for each of 16 rows.
All ones escapes to 16 literal scales, including the all-high case.
The [kernel](fused.cpp) applies scales in registers. FP4 codes stay packed.
The layout supports sequential scans. All 212,336,640 codes and 6,635,520
scale bytes round-tripped exactly. Payload fell from 112,803,840 to
107,105,824 bytes (−5.05%), excluding containers and scratch space.

## Results

One EPYC 9V74 thread, GCC 14.2. Six DeepSeek V4.1 Flash experts from
layers 0, 19, 39, 10, 30 and 38. Simulated Gaussian inputs, with every
251st value multiplied by 32 on half the sweeps. Each pair uses identical
inputs. Kernel order reverses on alternating sweeps after two warm-ups.

| Screening, 144 sweeps per workload | Best matching raw scales | Mask |
| --- | ---: | ---: |
| 18 FP32 lookup projections | 9.737 ms | 9.771 ms |
| 18 INT8 VNNI projections | 4.830 ms | 5.103 ms |
| 18 INT16 VNNI projections | 5.271 ms | 5.320 ms |
| 18 FP8-input projections | 5.148 ms | 5.007 ms |
| Six FP8-input experts | 5.714 ms | 5.528 ms |

The 128-entry mirrored pair table was slower (10.898 ms with masks).
The winning path uses BF16 dot products with four FP32 accumulators.
Its native control interleaves 64 raw scales after each KiB of FP4 codes.

**Confirmation** used the same six experts with new seeds and four other
logical CPUs, one at a time. Median sweep time fell from 5.823 to 5.703 ms
(−2.07%). The median paired native/mask ratio was 1.0243×. Masks won
262/384 pairs. All 11,796,480 final output values matched bit for bit.

Expert timings include simulated [FP8 activation quantization](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/kernel.py),
gate/up projections, clamped SwiGLU, requantization and down projection
with unit routing weight. Preparation, loading and verification are excluded.
The FP8 projection-only test starts with quantized inputs. No routing,
attention, GPU, full-model throughput or quality measurements.

## Reproduce

Summarize [archived trials](fused_trials.csv) with Python alone.
The reference column compares against FP32 lookup during screening and
the interleaved native layout during confirmation.

```sh
python3 reproduce/fused.py
```

For a new run use Linux x86-64, GCC, taskset, zlib development headers,
libdeflate.so.0 and AVX-512 F/BW/VL/VBMI/VNNI/BF16. From the repository root
with Python 3.12 and an unused sample directory, run

```sh
python3 -m pip install numpy==2.3.5 zstandard==0.25.0
python3 reproduce/fetch_sample.py scale-sample
python3 reproduce/fetch_sample.py scale-sample --validation
python3 reproduce/fused.py --sample scale-sample --trials fused-run.csv
```

By default both tests use the first available CPU. Add
`--cores 3 5 7 --pairs 0 2 6 8` to match the recorded CPU IDs and seeds
if available, or `--smoke` for two sweeps. The harness checks the pinned
tensor hashes, scale range 117–124, code permutations and output equality
against the corresponding native arithmetic.
