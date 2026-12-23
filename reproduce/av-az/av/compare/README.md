# AV · Shared ARM kernel benchmark

**The clearest benefit came with several inputs ready.** At three inputs on the M1 Max, AU2 ran the gate and down projections at 1.799× and 1.815× the tested SDOT rates. At four, that comparison narrowed to 1.215× and 1.242× as both paths could process a group together.

The [harness](src/compare.cpp) measures what happens when one to eight independent requests need the same quantized matrix. It uses actual weights and last-token activations from eight fixed prompts. The reference calls the CPU `vec_dot` from llama.cpp b13467 once per output. The timed control loops over rows, then requests. This isolates the arithmetic. It bypasses the scheduler and does not measure full inference.

- **M1 Max.** Apple Clang 17, `-O3 -mcpu=apple-m1`. For two IQ4_XS feed-forward matrices we compare the [FastPath64 SDOT routines](https://github.com/Marc-Dvci/fastpath64/tree/afc0825d4d08b2dbfaa9d9b493089793659e40f6) against the shared [AU2 path](../../../arm-atlas/code/au2_runtime.hpp). There is no I8MM result here.
- **Raspberry Pi 4.** 64-bit Linux, g++ 13.3, `-O3 -mcpu=cortex-a72` at nice level 10. For the Q5_K vocabulary projection we additionally compare the ARM routines from [proposal #33374](https://github.com/ggml-org/llama.cpp/pull/33374) at [e68527f9](https://github.com/rjtokenring/llama.cpp/blob/e68527f9bc0a2d117d67efec04fb65abff9ddf91/ggml/src/ggml-cpu/arch/arm/repack.cpp#L5977-L6069). The [A72 kernel](../../../arm-atlas/code/au2_a72.hpp) is forced for complete groups of four. This bypasses the normal small-batch selection policy.
- **Both.** The same compact Qwen3-0.6B-Base GGUF, one CPU thread for the projection, gate (3,072 × 1,024), down (1,024 × 3,072) at layer 24 and the entire tied vocabulary (151,936 × 1,024). Each device captures its own inputs with b13467 and shares the same Q8_K bytes across methods. Cross-device equality of activations is not assumed. No GPU, core pinning or power measurement.

## Results

| Inputs | M1 gate vs SDOT | M1 down vs SDOT | Pi 4 head vs #33374 | Pi 4 head wins |
|---:|---:|---:|---:|---:|
| 1 | 1.069× | 1.083× | 1.090× | 4/6 |
| 2 | 1.564× | 1.544× | 1.537× | 6/6 |
| 3 | 1.799× | 1.815× | 1.713× | 6/6 |
| 4 | 1.215× | 1.242× | 1.209× | 6/6 |
| 5 | 1.167× | 1.183× | 1.199× | 6/6 |
| 6 | 1.323× | 1.364× | 1.378× | 6/6 |
| 7 | 1.476× | 1.504× | 1.478× | 6/6 |
| 8 | 1.414× | 1.415× | 1.165× | 6/6 |

On these two feed-forward shapes, AU2 finished first in all 96 paired trials against FastPath64. Both matched all 884,736 checked values exactly across timed rounds. At width three, Thales handles the three requests together while the tested SDOT proposal processes three separate matrix-vector calls. At widths four and eight FastPath64 has a complete group to process, and the difference shrinks. The SDOT weight buffer adds 1,671,168 bytes per matrix in the benchmark. Median setup by shape and width was 0.136–0.147 ms.

On the Pi vocabulary projection, the Thales path won 46/48 trials against the proposed Q5_K routines. It matched 32,818,176 checked values exactly. The other path showed a maximum absolute difference of 0.00000573 and no change of the largest row on these eight inputs. Its extra packed buffer occupied 106,962,944 bytes and median setup by width ranged from 110.78 to 119.80 ms. The single-request result varied in earlier runs, so a change to the single-request default would need stronger evidence.

This is evidence for sharing work across a small batch. Neither comparison includes a complete server or a competing end-to-end runtime. The [AU2 full-model comparison](../../../arm-atlas/AU2.md) and [A72 follow-up](../../../arm-atlas/AU2-A72.md) compare our own workers. For a common review, keep widths 1 through 8, include repacking in a cold run, and verify request latency against the current upstream dispatch on the same host.

## How to read the trials

One discarded round precedes six measured rounds. For three methods each permutation appears once. For two methods the order alternates. Timed entries average six calls for a small matrix and one for the vocabulary. The rate ratio is the geometric mean of paired baseline time divided by Thales time. Above one favors Thales. Times in the summary are medians. Each timed entry checks the final output against a separately computed CPU reference. Counts include repeated rows across widths and trials.

Thales requires bitwise equality. The peer routines must stay below 0.001 absolute error, with maximum error, differing float patterns and changes to the largest row recorded per entry. A largest-row change in an intermediate layer would not by itself imply a changed next token.

Quantization and prompt generation happen before timing. Each comparison with a repacked path refreshes an extra weight buffer once per round and records that time separately, excluding allocation. An integrated loader might be able to discard the original. Activation panel preparation is timed. The peer routines use one GEMM for complete groups of four and a separate GEMV for each leftover input. Thales can process a leftover strip of two or three requests together. Buffers for the two methods coexist in this harness. The table counts the peer’s additional packed weights and panel, excluding stack space, shared activations and output arrays. These are warm process measurements. The vocabulary projection exceeds both CPUs’ fast local caches.

[Mac trials](results/m1.csv) · [Pi trials](results/pi4.csv) · [All ratios and setup costs](results/summary.csv) · [Standard full-model baseline](../standard/README.md)

## Reproduction

Follow [AU setup](../../../arm-atlas/REPRODUCE.md) and [AU2 build](../../../arm-atlas/AU2.md#build-and-run) using this checkout. Keep `kit`, `ref`, `include`, `batch/lib` and `batch/compact.gguf` in the working directory. `run.sh` checks the compact file against its SHA-256. Use Python 3.11 or later. Set `WORK` to the absolute path of the prepared directory. From this folder, run separately on each target.

```bash
set -euo pipefail
TOOL="$PWD"
mkdir -p measured
if [[ $(uname) == Darwin ]]; then
    host=m1
    (cd "$WORK" && bash "$TOOL/run.sh") > measured/m1.csv
else
    host=pi4
    (cd "$WORK" && nice -n 10 bash "$TOOL/run.sh") > measured/pi4.csv
fi
python3 -B summarize.py "measured/$host.csv" > measured/summary.csv
```

To regenerate the two-host summary, run `python3 -B summarize.py results/m1.csv results/pi4.csv`.

## Attribution

[FastPath64 extracts](src/fastpath.inc) come from patches 0001–0003 by Marc Donovici under [MIT](LICENSE.fastpath64). [Q5_K extracts](src/q5.inc) come from rjtokenring’s proposed ARM implementation under the [ggml MIT terms](LICENSE.ggml). Only the relevant compile paths and helpers are included. The harness adds data-layout declarations, packaging, timing and checks. It does not represent either complete project. See the [original project license](../../../../LICENSE) and [model and runtime terms](../../../arm-atlas/NOTICE.md). No authors have been contacted and no endorsement is implied.
