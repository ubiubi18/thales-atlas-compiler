# AV · Human review packet for the IQ4_NL ARM fallback

**The candidate fixed the large discrepancies on this pinned branch.** On each host 9,216 of 39,936 graph outputs exceeded 0.0001 absolute error before the change and zero did afterward. Small floating-point differences remain. This is a local check of the candidate. It says nothing about which code ships in other versions.

This offline reproducer targets the proposed [llama.cpp PR #30165](https://github.com/ggml-org/llama.cpp/pull/30165), specifically the [NEON path without DOTPROD](https://github.com/lukasdim/llama.cpp/blob/590d8533858a8405274d12dac6016f5627b2ac6a/ggml/src/ggml-cpu/arch/arm/repack.cpp#L546-L559) at `590d8533858a8405274d12dac6016f5627b2ac6a`. It tests IQ4_NL × Q8_0. Thales' Qwen3 experiment uses IQ4_XS × Q8_K, a different format. This check is specific to the proposed branch.

## Minimal failing input

For one 32-element input block and four output rows, set all quantization scales to one. Fill the packed weight bytes with `0x88`. Code 8 means +1. Set only activation index 4, counting from zero, to one.

| Output | Row 0 | Row 1 | Row 2 | Row 3 |
|---|---:|---:|---:|---:|
| Generic reference | 1 | 1 | 1 | 1 |
| Proposed fallback | 0 | 0 | 0 | 0 |
| Candidate correction | 1 | 1 | 1 | 1 |

The second low accumulator starts from the first one's partial sum. The final combination also uses the first high partial sum twice. The [two-line candidate](candidate.patch) keeps the low accumulators independent and adds corresponding halves before the horizontal reduction. The path that uses native dot products stays unchanged.

## Measurements

| Hardware and compiled path | One-hot GEMV | Random GEMV | GEMM |
|---|---:|---:|---:|
| Pi 4 NEON, proposed | 128 / 128 | 40,688 / 40,688 | 0 / 247,616 |
| Pi 4 NEON, corrected | 0 / 128 | 0 / 40,688 | 0 / 247,616 |
| M1 Max forced NEON, proposed | 128 / 128 | 40,688 / 40,688 | 0 / 247,616 |
| M1 Max forced NEON, corrected | 0 / 128 | 0 / 40,688 | 0 / 247,616 |
| M1 Max DOTPROD, both | 0 / 128 | 0 / 40,688 | 0 / 247,616 |

Counts above show mismatches over tested outputs. The Raspberry Pi 4 uses 64-bit ARM Linux and g++ 13.3.0. [Pi outputs](results/pi4/unit.csv) · [Mac outputs](results/m1/unit.csv) · [Pi example](results/pi4/example.txt) · [Mac example](results/m1/example.txt)

The [test](tests/check.cpp) covers all 32 one-hot positions across four rows and 4,096 deterministic randomized cases (seed 30165). Random cases use 1-8 blocks with 4-16 output columns, multiple strides and 4 or 8 input rows for GEMM. All scales are one so rounding of the floating-point scales cannot explain the difference. Counts are individual output values. M1 Max runs used Apple Clang 17. Compiling with `-mcpu=cortex-a72` selects the non-dot-product path even on that Mac. The native `-mcpu=apple-m1` build tests DOTPROD.

## Reproduce without a model

Use Apple Silicon or 64-bit ARM Linux with a C++17 compiler and Python 3.

```bash
bash run.sh > my-results.csv 2> my-example.txt
```

The script applies only the two substitutions to a temporary copy. It requires the uncorrected failure on the fallback and checks that the corrected path and control paths match the reference. On Mac the output includes both compile targets under one CSV header. Each three-line example prints reference, proposed, corrected. The patch also passed `git apply --check` against the pinned ARM source. To check a local checkout of that exact revision, set `LLAMA` to it and run this from the directory containing this README.

```bash
test "$(git -C "$LLAMA" rev-parse HEAD)" = "590d8533858a8405274d12dac6016f5627b2ac6a"
git -C "$LLAMA" apply --check "$PWD/candidate.patch"
```

The unit-scale checks use isolated [ARM functions](https://github.com/lukasdim/llama.cpp/blob/590d8533858a8405274d12dac6016f5627b2ac6a/ggml/src/ggml-cpu/arch/arm/repack.cpp) and [generic references](https://github.com/lukasdim/llama.cpp/blob/590d8533858a8405274d12dac6016f5627b2ac6a/ggml/src/ggml-cpu/repack.cpp) with a small host wrapper.

## ggml graph with actual quantization scales

The separate [graph driver](tests/graph.cpp) compiles the CPU library from the complete pinned branch on a Raspberry Pi 4 and an M1 Max with `-mcpu=cortex-a72 -march=armv8-a`. It loads the first 512 rows of Qwen3-8B layer 12's BF16 gate matrix, width 4,096. The branch's own `ggml_quantize_chunk` creates 2,097,152 IQ4_NL weights once per process. The two paths receive the exact same bytes. Inputs are deterministic, synthetic float vectors (MT19937 seed 30165). A single CPU thread runs `ggml_mul_mat` with ordinary CPU storage and with the [CPU_REPACK buffer](https://github.com/lukasdim/llama.cpp/blob/590d8533858a8405274d12dac6016f5627b2ac6a/ggml/src/ggml-cpu/repack.cpp#L5077-L5088). The harness requires an active repack type and a changed layout. The backend reported `iq4_nl_4x4` for each repack.

| Host | Code | Outputs | Absolute error > 0.0001 | Maximum error | Largest row changed / 78 | Different bits |
|---|---|---:|---:|---:|---:|---:|
| Pi 4 | [Proposed](results/pi4/graph-before.csv) | 39,936 | 9,216 | 5.56372 | 16 | 35,946 |
| Pi 4 | [Corrected](results/pi4/graph-after.csv) | 39,936 | 0 | 1.91e-6 | 0 | 34,711 |
| M1 Max | [Proposed](results/m1/graph-before.csv) | 39,936 | 9,216 | 5.56372 | 16 | 36,108 |
| M1 Max | [Corrected](results/m1/graph-after.csv) | 39,936 | 0 | 2.38e-6 | 0 | 34,945 |

The last column counts floats with a different bit pattern. At widths 4, 8 and 12 the matrix-matrix path already agreed to within 0.0001. At all other widths from 1 to 12 the proposed fallback missed this tolerance on every output of the leftover columns. The correction removes the large errors on this fixture. Small numerical differences remain. All batches use prefixes of the same twelve input vectors. The largest gate row has no direct interpretation as a predicted token.

The CPU-only static builds used CMake 4.3.4 with Apple Clang 17 on Mac and CMake 3.31.6 with g++ 13.3 on Pi. The ARM target deliberately disables DOTPROD. The Mac used four compile jobs and the Pi used two. Run `python3 -B tests/summary.py results/pi4` or replace `pi4` with `m1` to check the archived tables.

The following commands download the pinned public branch and the [Thales gate sample](https://github.com/ubiubi18/thales-atlas-compiler/blob/c680ec207cb70d97182ab803adb5632d28d91e10/reproduce/pte-switch/NOTICE.md) assuming a fresh directory within this experiment. If the gate files already exist, reuse `inputs/gate_12.bin` and skip the Thales clone and fetch. Only the original weight file is read. The driver applies the patch to an extracted temporary copy of the fork.

```bash
git clone --filter=blob:none https://github.com/ubiubi18/thales-atlas-compiler.git thales
git -C thales checkout --detach c680ec207cb70d97182ab803adb5632d28d91e10
python3 -B thales/reproduce/pte-switch/code/fetch_weights.py
curl -fsSL "https://codeload.github.com/lukasdim/llama.cpp/tar.gz/590d8533858a8405274d12dac6016f5627b2ac6a" -o branch.tgz
bash graph.sh branch.tgz inputs/gate_12.bin graph-run
```

## Review boundary

The candidate is for human review at the pinned revision. Review the split accumulators, the one-hot counterexample, and the untouched DOTPROD and GEMM paths. Recheck the target branch and follow its [contribution rules](https://github.com/ggml-org/llama.cpp/blob/f81a5a79b057ddc4f09ca02718eaa037b16dc07b/CONTRIBUTING.md) and [AI policy](https://github.com/ggml-org/llama.cpp/blob/f81a5a79b057ddc4f09ca02718eaa037b16dc07b/AGENTS.md) before considering any upstream contribution. The candidate and its tests were developed with AI assistance.

This is a backend integration check with actual weights. A full language model run and task-level quality checks remain open. No change, issue, unsolicited review or message was sent to the author.

[ggml MIT license](LICENSE.ggml) for the excerpts and original reference. [MIT license](LICENSE) for the test harness and original changes. The line ranges are in each source file.
