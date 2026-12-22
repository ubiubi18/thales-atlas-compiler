# Can ordinary four-bit files reuse directions?

**Yes. Repeating directions are common even in randomly generated four-bit
numbers.** The useful question is how much it costs to find and reuse a score.
We tested three existing MLX Community Qwen3 checkpoints, without retraining,
altering the weight files or executing downloaded model code.

## What repeats?

For inputs (2, 1), code pair (3, 4) gives 10. Code pair (6, 8) gives twice as
much. A four-bit value has 16 possibilities. Two such values make 256 codes.
Removing (0, 0) and merging positive multiples leaves 145 directions.
The runner computes their scores once for each current input pair. It expands
them into a table indexed by the original byte.

MLX affine Q4 associates each group of 64 weights with its own scale `s` and
offset `b`. For two codes `a, c` and inputs `x, y`, the actual contribution is

```text
(s × a + b) × x + (s × c + b) × y
= s × (a × x + c × y) + b × (x + y)
```

We can share the inner score across rows **only for the same input values
in the same columns**. The output rows still need their scale and offset.
Even exactly repeated code directions can point different ways after the
offset is included. Each new token generally brings new inputs. The geometry
can be saved in advance. The scores must be calculated again.

## What the public files contain

We sampled the first adjacent pair in each group of 64 columns in all 28
key projections. That gives 448 separate column pairs, each spanning 1,024
output rows, or 458,752 observations per file. We counted exact directions
separately at each position. Zero vectors have no direction. Opposite
directions stay distinct. The BF16 control is the original Base checkpoint.

| File | Average directions per 1,024 rows, codes only | After scale and offset |
|---|---:|---:|
| [MLX Base 4-bit](https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit/tree/f493c65c2f0ff5a5fe37cc435cf8e2f1b6e72cf7) | 126.0 | 399.1 |
| [MLX 4-bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8) | 125.7 | 397.4 |
| [MLX 4-bit DWQ](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit-DWQ/tree/e630d870397d5a2d95fe0c9075c6f499fc0fc5c8) | 125.7 | 859.6 |
| [Original Base BF16](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd) | — | 1,020.5 |
| Uniform random four-bit pairs | 143.0 | — |

The three public files average about eight raw pairs per observed code direction.
Even random four-bit codes average about seven. The comparable count in the
original higher-precision Base weights is about one. Repetition alone does not
show that an author designed a model around this geometry. The sample covers
the key projections, so other projections or model families may differ.

[Exact counts](results/direction-counts.csv) · [Count implementation](count_directions.py) ·
[Lookup code](directions.hpp) · [Direct CPU code](https://github.com/ubiubi18/thales-atlas-compiler/blob/main/reproduce/ba-bc/bc/target.hpp)

## Which shortcut paid for itself?

We timed each configuration four times on one Apple M1 Max CPU. All columns
give **total generated tokens per second**, including prompt processing.
Compare within one row. We used the same weight file for all four columns.

| Checkpoint | Serial, prefix saved | Four together, no prefix saved | Four together, prefix saved | Four together, prefix saved, direction lookup |
|---|---:|---:|---:|---:|
| [MLX Base 4-bit](results/Qwen3-0.6B-Base-4bit.csv) | 10.97 | 10.24 | **14.85** | 2.16 |
| [MLX 4-bit](results/Qwen3-0.6B-4bit.csv) | 11.07 | 10.81 | **14.95** | 2.15 |
| [MLX 4-bit DWQ](results/Qwen3-0.6B-4bit-DWQ.csv) | 10.91 | 10.43 | **15.47** | 2.16 |
| [Thales Q4](results/thales.csv) | 11.79 | 11.04 | **16.31** | 2.32 |

Each link opens the raw measurements. Within each checkpoint, all four paths
produced the same 96 token IDs in every run. Matching this small set does
not guarantee identical scores or future generations.

- **Batching** helped on all three public files. With prefix reuse held fixed,
  four requests at once gave 35–42% more throughput than one at a time.
- **Remembering the identical prefix** helped on these related requests. With
  four streams held fixed, skipping 128 input positions gave 38–48% more
  throughput. These improvements have different baselines and cannot be added.
- **Direction lookup** delivered 85–86% fewer tokens per second than direct
  arithmetic on the three public files. The direct kernel unpacks each row
  once for the batch. The table implementation computes and looks up scores
  separately for each input. This measures the two implementations as a whole,
  including their different use of batching. It cannot prove a limit for
  every possible direction kernel.

The [summary](results/same-weights.csv) uses the geometric mean of the four
runs. These are short timings on a shared machine, with small samples and
other background activity. The earlier [six-matrix comparison](results/arrow-summary.csv)
used a different model with the optional oscillator.

## Is switching from MLX-LM faster?

We compared the same public Base file and workload against MLX-LM directly.
The C++ runner reads the packed weights with FP32 arithmetic. MLX-LM uses
the checkpoint’s native BF16 scales and offsets by default. In the FP32
control, we widened these and the normalization weights to FP32 in memory,
leaving the packed four-bit codes unchanged. We used MLX-LM 0.32.2 and
MLX 0.33.0 with VECLIB_MAXIMUM_THREADS=1, OPENBLAS_NUM_THREADS=1 and
OMP_NUM_THREADS=2. Both runners use four streams,
32 cache slots and the same 128 skipped prompt positions. Timings include
the complete session after warm-up, with each pair alternating order.

| MLX-LM device | C++ CPU tokens/s | MLX-LM tokens/s | Equal first tokens of 12 | Equal positions of 96 |
|---|---:|---:|---:|---:|
| [CPU · BF16](results/native-cpu.csv) | 15.71 | 0.81 | 12 | 94 |
| [CPU · FP32](results/native-cpu-fp32.csv) | 15.64 | 4.89 | 12 | 96 |
| [GPU · BF16](results/native-gpu.csv) | 15.61 | 390.73 | 12 | 96 |

**For this CPU test, compare the FP32 row first.** Our direct runner
produced 3.20× as many tokens per second on the same
public Base file, with matching output IDs. Switching the MLX CPU calculation
from BF16 to FP32 made MLX itself about 6.1× faster here.
The 19.4× ratio against the BF16 CPU setting
also includes that difference in precision. The MLX-LM GPU implementation
was 25.0× faster than our CPU runner. If you have an
M1 Max and want to run the public Base model quickly, use the GPU.

The custom CPU path uses vector arithmetic and batching. It does not use
the direction table for this comparison. MLX-LM and our C++ program
also differ in framework overhead and how they process prompts. This test
does not isolate any one implementation change or compare every CPU runtime.

The first prediction for each request always sees the same text. If one
prediction changes, later inputs may differ, so the 96-position comparison
is a consistency check. It is not a quality score. A separate [GPU FP32 control](results/native-fp32.csv)
used the same packed codes, with MLX non-packed tensors expanded to FP32.
It matched 12 of 12 first predictions and
96 of the 96 output positions. That single control is for
checking the reader. Our timing results do not cover longer sequences,
other libraries, other hardware or other architectures.

## Try a public file

The standard `run.py` verifies the custom checkpoint. For this test use
`compare_directions.py`. It recognizes the three specific files above by
SHA-256, builds a temporary offset index, reads the original MLX BF16 scales,
offsets and norms into FP32 and maps the four-bit codes unchanged. A differently
formatted or unknown checkpoint is rejected. A safetensors container does
not specify how to execute a model.

Start in `reproduce/qwen3-thales/` on an Apple Silicon Mac with Python 3.11+
and Command Line Tools. The public MLX tests below work without our model.
The Thales Q4 checkpoint is private on Hugging Face while research continues. Only the optional Thales Q4 comparison requires an existing copy or authorized access.

```sh
mkdir -p public-base
url=https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit/resolve/f493c65c2f0ff5a5fe37cc435cf8e2f1b6e72cf7
curl -fsSL "$url/model.safetensors" -o public-base/model.safetensors
curl -fsSL "$url/tokenizer.json" -o public-base/tokenizer.json
python3 -m pip install tokenizers
python3 compare_directions.py --external public-base/model.safetensors --prompt 'The capital of France is' --tokens 4
python3 compare_directions.py --external public-base/model.safetensors --prompt 'The capital of France is' --tokens 4 --directions
python3 count_directions.py public-base/model.safetensors
python3 compare_directions.py --external public-base/model.safetensors --pairs 4 > my-base.csv
```

If you already have the complete Thales Q4 folder, run this optional comparison from that folder.

```sh
python3 compare_directions.py --pairs 4 > my-thales.csv
```

The prompt option uses raw text with no chat template and allows 64 total tokens. Put the matching
`tokenizer.json` beside each model. The fixed benchmarks require no external
tokenizer. To fetch the two other files and repeat the count with the BF16
source from the [main benchmark](BENCHMARK.md), use

```sh
mkdir -p public-q4 public-dwq
curl -fsSL 'https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/resolve/73e3e38d981303bc594367cd910ea6eb48349da8/model.safetensors' -o public-q4/model.safetensors
curl -fsSL 'https://huggingface.co/mlx-community/Qwen3-0.6B-4bit-DWQ/resolve/e630d870397d5a2d95fe0c9075c6f499fc0fc5c8/model.safetensors' -o public-dwq/model.safetensors
python3 count_directions.py original.safetensors public-base/model.safetensors public-q4/model.safetensors public-dwq/model.safetensors
python3 compare_directions.py --external public-q4/model.safetensors --pairs 4 > my-q4.csv
python3 compare_directions.py --external public-dwq/model.safetensors --pairs 4 > my-dwq.csv
```

For the optional MLX-LM comparison, use the Python environment in section 3
of [the benchmark guide](BENCHMARK.md). It does not need ParoQuant. In our CPU BF16 test a single measured session took about two minutes, plus warm-up.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python compare_mlx.py public-base/model.safetensors --device cpu --pairs 4 > my-mlx-cpu.csv
python compare_mlx.py public-base/model.safetensors --device cpu --float32 --pairs 4 > my-mlx-cpu-fp32.csv
python compare_mlx.py public-base/model.safetensors --device gpu --pairs 4 > my-mlx-gpu.csv
python compare_mlx.py public-base/model.safetensors --device gpu --float32 --pairs 1 > my-mlx-gpu-fp32.csv
```

Every session uses 12 fixed requests and produces 96 greedy tokens. File
loading, compilation and warm-up are excluded. Report the geometric mean of
`96000 / total_ms` in tokens/s. Pairs alternate order. Keep the results for
serial execution, batch size four, matching prefixes and direction lookups
separate. Different arithmetic may change a borderline token, after which
later predictions have different inputs.
