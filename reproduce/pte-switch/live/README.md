# Qwen3-8B cached adapter views

**A 102× faster switch left the full cycle near 117 seconds.** On the ARM64 Linux VM it took a median of 116.820 s originally and 117.282 s with prepared views. The ranges overlapped. The sum of three switches fell from 99.428 to 0.979 ms. The original switches used about 0.085% of the cycle, comparing the separate medians. Generation dominated the wait. Median setup per group rose from 2.816 to 3.142 seconds.

[Proposed upstream patch](cached-views.patch) · [Raw trials](results/session.jsonl) · [Summary](results/summary.csv) · [Verification](results/checks.txt) · [Attribution and licenses](../NOTICE.md)

## What changes

We adapted [alesha-pro’s live demo](https://github.com/alesha-pro/weird-silicon/tree/063d4e43b0018a066648b13bc0c42a55a02f220c/02-pte-tuning). Its [existing C demo](https://github.com/alesha-pro/weird-silicon/blob/063d4e43b0018a066648b13bc0c42a55a02f220c/02-pte-tuning/pte_mmu_demo.c) already illustrates several virtual views. Our contribution is an opt-in PyTorch implementation for the live generation path, a lifetime test and a controlled full-model comparison.

* The default resets the single mapping and applies the original page operations on each adapter change.
* `--cached-views` prepares base, SQL/JSON and Style-Math mappings once. A switch reassigns the eight `gate_proj.weight` parameters to existing views. Both paths use the same read-only backing file and two unchanged upstream `.pte` files. No retraining, separate rank table or compressed adapter decoder is needed.
* The original weights are checked before binding and restored on exit. The mapped storage lives as long as a tensor alias references it. A failed cached mapping is discarded. The integration test checks setup failures, failed live remapping, restoration, alias lifetimes, wrong page size, thread ownership and cleanup.

This is for one exclusive inference owner in eager CPU mode on **4 KiB Linux**. Finish each request and discard its KV cache before switching. Rebinding eight modules is sequential. Concurrent forwards, mutation, training, graph capture and writes through views are unsupported. PyTorch warns that it cannot enforce read-only tensor storage. The OS mappings are read-only and writes could terminate the process. Use trusted, immutable local inputs throughout.

## Measured costs

| Per base → SQL → Math → base cycle | Default remapping | Cached views |
|---|---:|---:|
| Switch time during generation, median | 99.428 ms | **0.979 ms** |
| Switch-only loop, median | 25.085 ms | **0.0265 ms** |
| Generation alone, median | 116.727 s | 117.281 s |
| Switching plus generation, median | 116.820 s | 117.282 s |
| Minimum to maximum | 113.595–120.911 s | 110.947–120.730 s |
| Setup per group, median | 2.816 s | 3.142 s |
| Teardown per group, median | 2.94 ms | 61.65 ms |
| Four cycles plus both setups and teardowns, total | 473.783 s | 472.650 s |

The switch-only loop never touches the weights through inference. Its times are much smaller and sensitive to timer overhead. During generation the default performs 5,838 and 4,606 adapter page operations plus base resets. Caching moves the page operations to setup. Medians were calculated per metric, so adding separate medians can give a different value. Setup includes opening and checking the backing tensors and binding views. Totals exclude model loading, reference runs, validation, memory sampling and switch-only loops. The opposite signs of the median and total changes reinforce the need for caution about generation throughput.

| Process memory after each cycle, median | Default | Cached |
|---|---:|---:|
| Virtual address space, KiB | 18,175,976 | 19,749,352 |
| RSS, KiB | 15,228,388 | 16,770,596 |
| Proportional set size, KiB | 15,228,317 | 15,200,155 |
| Mapped regions | 644.5 | 20,736.5 |

The cache added about 1.5 GiB of virtual address space and 20,092 regions. RSS counts aliases. Proportional memory stayed close across runs. These process metrics exclude kernel mapping metadata and host-side virtualization costs. Mapping limits, page residency, setup and teardown matter for larger adapter sets.

## Test design

We ran Qwen3-8B with **8,190,735,360 BF16 parameters** on an Apple M1 Max host with 32 GiB of unified memory. An isolated ARM64 Linux guest used six virtual CPUs, 19,200 MiB configured RAM, 4 KiB pages and virtiofs-backed files. The kernel was 7.0.12-linuxkit. The host used swap during the experiment. This was a virtualized CPU test, distinct from the [Raspberry Pi 4 gate benchmark](../README.md) and from the original AMD EPYC demonstration. The 3.10× result in that Pi test includes synthetic gate passes. It cannot be applied to text generation.

We loaded the checkpoint once. Two unbound reference requests used the actual upstream SQL and Math prompts. The four measured groups used remap, cached, cached, remap in that order. Each group entered a fresh context and ran two cycles. Each cycle used SQL on the SQL prompt, Math on the Math prompt, and restored base on the SQL prompt. Each request generated two greedy tokens, covering prefill and one cached decode step. Inputs were tokenized before timing, unpadded and batch size one. Timing spans adapter selection and `model.generate`, including raw logits collection. Tokenization, text decoding, hashing and file I/O for the results are excluded. Ten additional switch-only cycles followed each group.

All 24 timed requests matched the reference for their state on token IDs and every byte of 303,872 FP32 logits per request. Adapter references are the first default-remap calls. Every base restore matched the original unbound SQL reference. Both adapters changed logits relative to the unbound model on the same input. The backing hash stayed unchanged. With four cycles per path, two short prompts and one VM, this experiment does not establish accuracy, fine-tuning gains or sustained throughput.

## Reproduce

For offline verification, run from this directory with Python 3.11 or newer and assertions enabled.

```bash
python3 report_live.py results/session.jsonl /tmp/pte-live-summary.csv
cmp results/summary.csv /tmp/pte-live-summary.csv
sha256sum -c SHA256SUMS
```

For the full run use a fresh directory on Linux with 4 KiB pages, enough mapping capacity, a C compiler and room for roughly 16.4 GB of checkpoint data plus the separate 768 MiB backing file and Python environment. We used Python 3.12.16 and CPU PyTorch 2.8.0. Start in `reproduce/pte-switch/live` and keep the same Bash session. Check the [terms](../NOTICE.md) before downloading inputs.

```bash
set -euo pipefail
KIT=$PWD
WORK=$(mktemp -d)
cd "$WORK"
test "$(getconf PAGESIZE)" = 4096
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 transformers==4.57.3 accelerate==1.12.0 numpy==2.2.6 safetensors==0.6.2
git init -q upstream
git -C upstream remote add origin https://github.com/alesha-pro/weird-silicon.git
git -C upstream fetch --depth=1 --filter=blob:none origin 063d4e43b0018a066648b13bc0c42a55a02f220c
git -C upstream sparse-checkout set 02-pte-tuning
git -C upstream checkout --detach FETCH_HEAD
git -C upstream apply --check --whitespace=error-all "$KIT/cached-views.patch"
git -C upstream apply --whitespace=error-all "$KIT/cached-views.patch"
DEMO="$WORK/upstream/02-pte-tuning"
cc -O3 -Wall -Wextra -Werror -fPIC -shared "$DEMO/libpte_mmu.c" -o "$DEMO/libpte_mmu.so"
python "$KIT/verify_model.py" "$WORK/model" --download
python - <<'PY'
import json
import torch
from pathlib import Path
from safetensors import safe_open
root=Path("model")
index=json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
with open("backing.bin","xb") as out:
    for layer in (12,15,18,21,24,27,30,33):
        key=f"model.layers.{layer}.mlp.gate_proj.weight"
        with safe_open(root/index[key],framework="pt",device="cpu") as f:
            w=f.get_tensor(key).contiguous()
            assert tuple(w.shape)==(12288,4096)
            out.write(w.view(torch.uint8).numpy().tobytes())
PY
chmod 400 backing.bin
export PYTHONPATH="$DEMO" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
python "$DEMO/test_views.py" "$WORK/backing.bin" "$DEMO/adapters"
python "$KIT/bench_live.py" "$WORK/model" "$WORK/backing.bin" "$DEMO/adapters" session.jsonl \
    --threads 6 --tokens 2 --cycles 2
python "$KIT/report_live.py" session.jsonl summary.csv
```

The measured backing file was assembled from the eight verified gate tensors used in the Pi benchmark. The commands above extract those tensors from the full model and enforce the same SHA-256. For the interactive demonstration, use the following command after the setup above. Omit `--cached-views` to use the default path.

```bash
python "$DEMO/live_mmu_generate.py" --model_path "$WORK/model" --backing "$WORK/backing.bin" \
    --threads 6 --cached-views --out_json "$WORK/demo.json"
```
