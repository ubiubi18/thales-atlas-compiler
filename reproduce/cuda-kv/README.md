# Integer KV prefix sharing on CUDA

**Target** — one or two [RTX 5090 GPUs](https://developer.nvidia.com/cuda/gpus)
(`sm_120`). **Status** — host tests and Clang PTX generation passed. NVIDIA
assembly, execution and timings are pending. This is a standalone
grouped-query attention benchmark using synthetic projected inputs.

### Orchestration

Batch workers using the same model, adapter state and common leading tokens.
Place shared instructions and documents first, then append each task. The
scheduler processes the common prefix once. Each worker writes to a private
tail. Different models, different origins or unrelated prompts have no shared
prefix. There is no model swapping or persistent disk cache.

### Run

Use 64-bit Python 3.10+ and the standard library. The GPU path requires a
driver for the RTX 5090 and [CUDA Toolkit 12.8 or newer](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html)
with `nvcc`, `ptxas`, `cuobjdump` and a supported host compiler on PATH.
Run the host checks first. The GPU commands stop on a failed check.

```sh
cd reproduce/cuda-kv
python3 -B test.py
python3 -B run.py --devices 0
python3 -B run.py --devices 0 1 --bench 16 512 512 > full.json
python3 -B run.py --devices 0 1 --bench 16 512 256 > partial.json
python3 -B run.py --devices 0 1 --bench 16 512 0 > unrelated.json
```

`--bench` takes streams (2–16), input length (1–768) and shared length
(0 to input length). Use `--devices 0` for the same workload on a single GPU.
Ordinals follow `CUDA_VISIBLE_DEVICES`.

### Verify

- [Build gate](audit.py) inspects PTX, assembles that PTX into one native
  cubin and checks [SASS](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)
  before loading the audited bytes. Unknown opcodes, floating-point operations
  and incomplete listings stop the run. There is no CPU fallback or PTX JIT.
- [Kernels](kv.cu) use signed integer dot products, one maximum and one
  Q20 normalization over both segments. Weighted sums are 64-bit. A shift
  and subtract divider rounds ties away from zero without reciprocal math.
  Q and K magnitudes are bounded by 65,535 and 131,071. Symmetric int32 V
  gives an absolute numerator below 2⁶² at 1,152 positions.
- [Reference](reference.py) uses unbounded integers and logical positions.
  Both reduction widths must match 178,688 scores and 434,176 attention
  values. Checks cover causal masking, ties, divergent continuations,
  repeated first IDs and the 1,152-position limit.
- [Execution](attention.py) partitions eight KV heads and 32 query heads
  across devices. A two-GPU run assigns four KV heads and 16 query heads
  to each GPU. Ranges stay local. The host submits both streams before
  synchronization and compares the reassembled output digest against an
  untimed one-GPU control.

### Read the result

One warm-up pair precedes seven randomized pairs. The JSON reports host
nanoseconds from submission through synchronization. Inputs, allocation,
readback and per-element comparisons are outside the timer. A
`paired_ratio_ppm` above 1,000,000 favors sharing. Record the device,
driver and binary hashes with the raw observations.

For 16 identical 512-token inputs, one layer requests 64 MiB of KV with
separate caches and 4 MiB with sharing, summed across both GPUs.
These counts exclude Q, outputs, scratch and allocator overhead. The
benchmark measures prefill only. [Full-reader measurements on Metal](../shared-kv/)
use a different backend and workload.

### Optional PTX-only check

A Clang 21 build with the NVPTX backend can check device code without
a CUDA driver. This does not assemble SASS or execute on a GPU.

```sh
clang -cc1 -std=c++17 -triple nvptx64-nvidia-cuda -target-cpu sm_120 -target-feature +ptx87 -fcuda-is-device -x cuda -O3 -DKV_NVPTX -S -o kv.ptx kv.cu
python3 -B test.py kv.ptx
```
