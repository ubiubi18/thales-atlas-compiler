# Standard CPU results for the ARM benchmark community

**The faster file changed with the workload.** At two threads on the M1 Max, 64 prompt tokens and 128 generated tokens took 1.404 seconds with Arm Q4 and 2.006 with the compact file. With 512 prompt tokens the order reversed. The [combined timings](#combined-prompt-and-generation) use stock llama.cpp. Neither model ran the shared Thales kernel.

The [llama.cpp ARM thread](https://github.com/ggml-org/llama.cpp/discussions/30069) asks for individual prefill and generation numbers, CPU features, build identity and the state of KleidiAI. The [SBC benchmark thread](https://github.com/ggml-org/llama.cpp/discussions/31103) requests reproducible hardware evidence. This local comparison records the requested shapes with a fixed CPU-only configuration. No submission was made.

## Files and quality

| Qwen3-0.6B-Base | File bytes | WikiText-2 test perplexity | MMLU sample |
|---|---:|---:|---:|
| [Arm Q4_K_M](https://huggingface.co/Arm/qwen3-0-6b-base-q4-k-m-llamacpp-raspberrypi5/tree/d4fc9e60f94d73c6442dc8ca705c2965b1ead63e) | 434,384,672 | 14.2247 | 581/1,140 |
| [Thales compact aaE](https://github.com/ubiubi18/thales-atlas-compiler/tree/c680ec207cb70d97182ab803adb5632d28d91e10/reproduce/qwen-pi/compact) | 349,791,712 | 14.6267 | 581/1,140 |

The compact file saves 19.47%. These quality values come from the earlier [Thales quality study](https://github.com/ubiubi18/thales-atlas-compiler/tree/c680ec207cb70d97182ab803adb5632d28d91e10/reproduce/qwen-pi/compact#storage-and-quality). The same score on the small sample masks 174 different decisions. The new tests cover speed only. Arm's target platform was Pi 5. All Raspberry Pi measurements here were made on a Pi 4.

The release benchmark displays the compact file as `F16`. The [actual tensor inventory](https://github.com/ubiubi18/thales-atlas-compiler/tree/c680ec207cb70d97182ab803adb5632d28d91e10/reproduce/qwen-pi/compact) has 179 IQ4_XS, nine Q4_K, seven Q5_K, one Q2_K, one Q6_K and 113 FP32 tensors. Its output field `model_size` counts tensors. The comparison above uses on-disk files including metadata.

## Unmodified llama-bench

| Host | Threads | Task | Arm tok/s | Compact tok/s | Compact rate ratio |
|---|---:|---|---:|---:|---:|
| M1 Max | 1 | tg128 | 74.91 | 41.94 | 0.560x |
| M1 Max | 1 | pp512 | 144.24 | 405.63 | 2.812x |
| M1 Max | 2 | tg128 | 112.74 | 72.44 | 0.643x |
| M1 Max | 2 | pp512 | 281.77 | 650.98 | 2.310x |
| M1 Max | 3 | tg128 | 131.81 | 99.17 | 0.752x |
| M1 Max | 3 | pp512 | 408.94 | 785.16 | 1.920x |
| Pi 4 | 1 | tg128 | 3.86 | 3.57 | 0.924x |
| Pi 4 | 1 | pp512 | 5.83 | 5.50 | 0.943x |
| Pi 4 | 2 | tg128 | 5.23 | 5.81 | 1.109x |
| Pi 4 | 2 | pp512 | 11.11 | 10.68 | 0.961x |
| Pi 4 | 3 | tg128 | 4.79 | 5.56 | 1.162x |
| Pi 4 | 3 | pp512 | 14.28 | 13.63 | 0.955x |

The table gives mean tokens per second over five repetitions at each thread count, first 512 synthetic prompt tokens (pp512), then a separate 128-token generation test (tg128). Each model ran in one process with thread counts 1, 2 and 3. Arm ran first, so model order and clock drift could affect these separate rates. The release includes standard repacking. Neither AU worker was involved.

The two machines favor different operations. At two threads on Pi 4 the compact model processed the prompt 3.9% more slowly while generating 10.9% faster, relative to Arm. Arm also led both one-thread Pi tests. At two threads on the M1 Max the compact model processed the prompt 2.31× as fast but generated 35.7% fewer tokens per second. These are separate stages in stock llama.cpp. They do not measure the custom multi-request worker.

## Combined prompt and generation

| Host | Prompt | Generation | Arm seconds | Thales seconds | Thales throughput ratio | Faster |
|---|---:|---:|---:|---:|---:|---|
| M1 Max | 64 | 128 | 1.404 | 2.006 | 0.700x | Arm |
| M1 Max | 512 | 128 | 3.848 | 3.541 | 1.087x | Thales |
| Pi 4 | 64 | 128 | 30.470 | 29.022 | 1.050x | Thales |
| Pi 4 | 512 | 128 | 87.330 | 88.087 | 0.991x | Arm |

Median seconds over six repetitions per case. The `-pg` test includes the specified prompt and generation in one timer. It uses synthetic tokens, with no request server, text input, sampling, output formatting or model load in the clock. Two threads, four separate invocations in compact / Arm / Arm / compact order, three repeats of each prompt length per invocation. Both use the same release, flags and thread count. These times were measured directly. They do not add times from the separate tests. Longer prompts change the cost of the following generation steps.

On the Mac, Arm finished the shorter case first in every run. For 512 prompt tokens the compact model finished first every time, cutting median elapsed time by 8.0%. The tested lengths bracket a change of winner. Two points cannot locate the crossover. The Pi 4 showed the opposite pattern for short prompts. All six compact times were below all six Arm times, saving 1.45 seconds or 4.8% at the median. On the long Pi test the Arm median was 0.76 seconds lower, but the observed ranges overlapped. Treat that result as close.

On the long Pi task, times ranged from 86.16 to 88.03 seconds for Arm and 87.17 to 89.87 for compact. These are sample ranges on a shared board. There were two process starts per model with three samples each. Six timings do not represent six independent machines.

## Environment

- [llama.cpp b13467](https://github.com/ggml-org/llama.cpp/releases/tag/b13467), build `ef5421c58`. Official macOS ARM64 and Ubuntu ARM64 archives. [Pinned release source and hashes](https://github.com/ubiubi18/thales-atlas-compiler/blob/c680ec207cb70d97182ab803adb5632d28d91e10/reproduce/qwen-pi/code/fetch.py). The manifest files check each executable, runtime library and model by SHA-256. No patched ggml libraries are used.
- Raspberry Pi 4 Model B rev 1.5, 4 GB, Linux 6.8.0-1068-raspi aarch64. [Linux CPU features](results/pi4/features.txt). Nice level 10 on a shared board. Three of its four threads were the maximum requested. The board reported `throttled=0x0` before and after the separate benchmarks and after the combined runs.
- Apple M1 Max, 32 GiB, macOS 27.2.1, arm64. Its CPU supports NEON and DOTPROD. Apple's Accelerate library is available. The release enumerates the Metal backend on startup. Devices were set to none and GPU layers to zero. KV and operator offloading were disabled explicitly. There is no energy measurement.
- KleidiAI was absent from the relevant release CPU libraries. We checked the binary feature marker in the two matching CPU libraries against [the pinned registration code](https://github.com/ggml-org/llama.cpp/blob/ef5421c58de4dc8a16d43b920701f5e83589621c/ggml/src/ggml-cpu/ggml-cpu.cpp#L743-L748). The Pi 4 uses the ARMv8.0 library. Thread placement and clocks were left to each operating system.

[Combined CSV](results/summary.csv) · [Pi 4 raw JSON](results/pi4/) · [Mac raw JSON](results/m1/)

## Reproduce

Build the [compact model](https://github.com/ubiubi18/thales-atlas-compiler/blob/c680ec207cb70d97182ab803adb5632d28d91e10/reproduce/qwen-pi/compact/REPRODUCE.md) in a private scratch directory first. Set `MODEL` to its absolute path. From this experiment directory, keep `results` intact and run the following in a fresh shell. These instructions fetch a pinned runtime and the public Arm comparison file.

```bash
set -euo pipefail
TOOL="$PWD"
: "${MODEL:?Set MODEL to your compact GGUF}"
git clone --filter=blob:none https://github.com/ubiubi18/thales-atlas-compiler.git thales
git -C thales checkout --detach c680ec207cb70d97182ab803adb5632d28d91e10
mkdir measured
cd measured
ln -s "$MODEL" compact.gguf
python3 -B - <<'PY'
import platform,sys
sys.path.insert(0,'../thales/reproduce/qwen-pi/code')
from fetch import engine,fetch,ARM
engine('mac' if platform.system()=='Darwin' else 'pi')
fetch('arm.gguf',ARM+'Qwen__Qwen3-0.6B-Base_llamacpp_optimized.gguf?download=true',
      '81e83328f92f91e2a6f16fda8ec4da34be7cd704521300446d54eeed7e1e031a')
PY
if [[ $(uname) == Linux ]]; then
    nice -n 10 bash "$TOOL/run.sh" pi4
    nice -n 10 bash "$TOOL/combined.sh" pi4
    python3 -B "$TOOL/summarize.py" pi4
else
    bash "$TOOL/run.sh" m1
    bash "$TOOL/combined.sh" m1
    python3 -B "$TOOL/summarize.py" m1
fi
```

Python 3.11+ is required for digest validation. [Original scripts](LICENSE) are MIT. The [Arm checkpoint](https://huggingface.co/Arm/qwen3-0-6b-base-q4-k-m-llamacpp-raspberrypi5/tree/d4fc9e60f94d73c6442dc8ca705c2965b1ead63e) and [Thales inputs](https://github.com/ubiubi18/thales-atlas-compiler/blob/c680ec207cb70d97182ab803adb5632d28d91e10/reproduce/qwen-pi/compact/REPRODUCE.md) retain their separate terms. No weights or runtime binaries are included.
