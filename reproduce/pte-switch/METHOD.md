# Experiments I and J

## Inputs

We use the SQL/JSON and Style-Math adapters from
[alesha-pro/weird-silicon](https://github.com/alesha-pro/weird-silicon/tree/063d4e43b0018a066648b13bc0c42a55a02f220c/02-pte-tuning)
and the eight corresponding BF16 gate projections of
[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218).
Layers 12, 15, 18, 21, 24, 27, 30 and 33 form a 768 MiB read-only backing
file. This experiment runs the gate projections with deterministic synthetic
inputs. It does not evaluate generated answers or complete transformer layers.

## I. Joint dictionary

Sort the 12,288 BF16 rows of each layer and input half by the sum of
squared weights, accumulated in FP64. The shared decoder table stores
196,608 row indices as 16-bit integers. For each half, positions at
ranks `r + 768·j` for `j` in 0 through 15 belong to one group. Within
a group there are 120 possible swaps. An explicit exception stores
both local row numbers and the layer-half selector in 32 bits.

The adaptive arithmetic coder in [paired.hpp](code/paired.hpp) measures
four layouts. Every stored file has a 32-byte header that covers the
mode, counts, exceptions, rank checksum, decoded checksums, payload size
and payload checksum. The decoder only needs the stored file, the
shared rank table and the algorithm. It can discard the table after decoding.

| Layout | Relation between tasks |
| --- | --- |
| independent | Two independent encodings with one header each |
| pooled | One arithmetic stream and header, independent statistics |
| conditional | Predict B occupancy from A and signal equal swaps |
| endpoints | Also signal a shared endpoint, then select among the remaining alternatives |

All counters start from equal half-counts. Occupancy counters reset per
layer and half. Swaps commute because every page appears at most once in
an adapter. The decoded standard PTE files can reorder records and reverse
pair orientations. The checks compare the complete destination-to-source
mapping, including untouched pages. Original record order is not retained.

## J. Native Linux integration

The benchmark uses a single reader on 64-bit ARM Linux with 4 KiB pages.
Every mapping is read-only and shared. The backing is opened read-only.
All fixed-address operations stay within views obtained for this benchmark.

- `upstream` calls the pinned, unmodified [libpte_mmu.c](code/libpte_mmu.c)
  on the original files. The loader resets the view, reads the records
  and installs both pages of each swap.
- `joint_remap` decodes once into two validated lists and issues the same
  reset and remap operations from memory in group order.
- `joint_cached` prepares and warms the base, SQL and math views in advance.
  The measured switch is a single-reader atomic pointer selection. The
  operating system does no remapping at selection time. This strategy is
  also possible with the original adapters. It needs extra virtual mappings
  and page tables. Its setup and warm-up times are reported separately.

Each cycle goes from base to SQL, then math, then base. Each transition
includes a switch followed by a full gate matrix-vector product across
all eight layers. Each method receives one warm-up cycle and seven timed
cycles. The method order is shuffled in each round with a fixed seed.
Cycle medians are taken after adding the three stages for each individual
round. Results are single-thread wall times and include any interference
from normal activity on this Pi. No CPU frequency was forced.

Before timing, the program compares all 196,608 pages per view with an
independent reference calculated from the original swap pairs. For the
numerical reference it physically swaps a temporary copy of one 96 MiB
layer at a time. Every timed output and warm-up output is checked bitwise.
The matrix code is the same NEON FP32 accumulation over BF16 weights in
all paths. Page checking and reference copies are outside the timer.
The rank build, joint decode, and cached-view setup are one-time costs.

The smaps figures cover only the backing file. PSS apportions shared
pages, while RSS counts each resident mapping. VmPTE covers page tables
for the whole process. The comparison process also retains an independent
live view for the two remapping methods. The Linux limit on VMAs must
accommodate the additional views. No system settings are changed.

## Reproduction on a Raspberry Pi

Use a fresh directory on an AArch64 Linux host with 4 KiB pages, GCC
with C++20 and NEON support, zlib development headers, Python 3.11 or
later, curl and GNU coreutils. Budget about 2 GiB of disk for fresh weight
preparation including the temporary individual tensors. The preparation
step downloads the pinned tensor ranges and creates `gates.bf16`.

```sh
python3 prepare.py
bash build.sh
nice -n 10 bash run.sh
```

Alternatively skip preparation and pass the path to an existing matching
read-only backing file as the sole argument of `run.sh`. Its SHA-256 must
match the upstream digest. The measured Pi run used this option with a
locally assembled backing file. The results directory is regenerated on
each run. The scripts need no elevated privileges.

To restore the two standard PTE files after a run, use the generated ranks.

```sh
./pack unpack generated/ranks.bin compressed/joint.ij sql.pte math.pte
```

## Attribution

The two original adapters and the reference Linux source are from
alesha-pro under the [upstream MIT license](LICENSE.upstream).
The joint adapter transforms those two files. Qwen's weights retain their
[upstream terms](https://huggingface.co/Qwen/Qwen3-8B). The package excludes
weights, ranks, compiled binaries and credentials. This independent research
benchmark is provided without warranty.
