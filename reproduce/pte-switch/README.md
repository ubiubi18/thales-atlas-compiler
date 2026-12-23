# Qwen3-8B page adapters

**Preparing adapter views saved about 98 milliseconds across three switches.** In the [full Qwen3-8B generation test](live/), the median time for a complete cycle was 116.820 s with ordinary switching and 117.282 s with prepared views. The timing ranges overlapped. All checked tokens and logits matched. The Raspberry Pi test below times only eight gate matrices.

## Raspberry Pi 4 gate benchmark

On a Raspberry Pi 4 Model B Rev 1.5 running 64-bit Linux with 4 KiB
pages, pre-mapping two adapters cut the median time for a complete cycle
from **2.664 s to 0.860 s**. Each cycle includes three switches and three
full passes over the eight gate matrices. The file format saved a further
142 bytes compared with the two earlier compressed files.

**When to try it.** Measure how much time switching takes in your workload. For frequent changes among known adapters, compare warm mappings with ordinary switching, including setup and teardown. Keep independent files if the adapters change separately.

## I. Joint dictionary

| Two adapters | Combined file bytes |
| --- | ---: |
| Original upstream PTE files | 41,840 |
| Previous separate atlas files | 6,978 |
| Updated coder, independent files | 6,878 |
| One header and stream, independent predictions | 6,845 |
| Conditional group activity and identical swaps | 6,840 |
| Also reuse one endpoint | **6,836** |

Both tasks occupy 712 common groups. Of those, 27 use the same swap and
244 share one endpoint. The remaining 441 select disjoint endpoints.
The new total is 83.66% below the original PTE files and 2.03% below
the two earlier atlas files. Only nine bytes of the latter saving come
from predicting one task from the other. The 384 KiB rank table is
derived once from the weights. Persisting a separate copy adds 393,216
bytes, bringing the two-task total to 400,052 bytes.

[Joint adapter](compressed/joint.ij) · [Storage controls](results/storage.csv) · [Checked mappings](results/verification.csv)

## J. Native Linux switches

| Method | SQL → math switch | SQL → math including gate pass | Complete cycle | Cycle range |
| --- | ---: | ---: | ---: | ---: |
| Original native loader | 358.438 ms | 968.583 ms | 2,663.664 ms | 2,572–2,769 ms |
| Joint file, decode once and remap each time | 360.852 ms | 983.804 ms | 2,644.575 ms | 2,495–2,785 ms |
| Joint file, pre-mapped views | Pointer selection | 286.970 ms | **860.229 ms** | 847–926 ms |

Seven measured rounds per path after warm-up. The cycle is base → SQL →
math → base. We measured the same matrix workload immediately after
each switch. The two remapping implementations had overlapping ranges.
The 3.10× throughput ratio comes from reusing warm mappings, which the
original file format can also support. The smallest pointer timings
are close to timer overhead. Pre-mapping would require appropriate
synchronization in a multi-reader application.

| One-time preparation | Time |
| --- | ---: |
| Generate rank table from eight layers, including file reads | 4,200.72 ms |
| Decode and validate both adapters, median of 15 in-memory trials | 4.72 ms |
| Create both cached mappings | 519.31 ms |
| First gate pass through each of the two views combined | 1,254.05 ms |

Charging all four costs to the cached path gives about 5.98 seconds of
preparation. At the observed median savings of 1.80 seconds per cycle,
that is roughly four cycles to break even. This is an estimate based
on warm timings. It excludes downloads, reference checks and build time.

The mapped weights retained 768 MiB of proportional set size and zero
private dirty KiB. Process page tables grew by 3,080 KiB. Backing-file
memory regions increased from 2 to 20,094 with two additional cached
views. Kernel memory for the regions is not included in the page-table
figure. The Pi reported no thermal throttling at the start or end.

[Per-transition measurements](results/timing.csv) · [Summary](results/summary.csv) · [Memory](results/memory.csv) · [Host](results/host.txt)

## Verification and limits

Both adapters matched every one of the 196,608 virtual pages. The 63 timed
passes produced 6,193,152 FP32 gate outputs that matched the explicit-copy
reference bit for bit. The backing hash was unchanged. These are native tests
of the eight actual Qwen3-8B gate matrices with synthetic inputs. They
do not establish full-model generation speed, task accuracy or training gains.

[Method, source attribution and commands](METHOD.md) · [Native checks](results/native.log) · [Before](results/before.sha256) · [After](results/after.sha256)

[Attribution, licenses and usage limits](NOTICE.md) · [Verify the source and adapter hashes](results/sources.sha256) with `sha256sum -c results/sources.sha256`.
