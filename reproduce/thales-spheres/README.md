# Thales spheres for a small character model

**A 25,885-byte archive restored all 110,203 bytes of one trained integer model.** The model learned a restricted set of weights from the start. Across eight paired fits the rebalanced six-sphere archive was about 1.3% smaller by median than the grid archive, 25,924.5 vs 26,257.5 bytes. The grid predicted better on all eight and ran just as fast.

The [memory study](ram/README.md) starts from the position-specific
Cartesian grid. It measures the cost of smaller caches on the original
model and tests how much more memory retraining can save.

[One and two spheres versus Cartesian grids](grids/README.md) compares
shared radii, position-specific radii, chord codes and stabilized training.
It includes a separate test on Shakespeare’s sonnets. The results below
describe the original experiment.

Giving the outer spheres more directions improved prediction loss in all
eight paired runs at the same byte budget. The revised six-sphere model
finished close to three spheres. Both trailed the grid.

**Speed depends on the comparison.** Against its expanded version the cached six-sphere runner sampled 2.09× as many characters per second. Giving the expanded model the same four-position cache reduced that ratio to 1.73×. The shared projections and cache also worked for the grid. The 76.5% saving for the single archive describes disk storage. The fast model structure used 6.5% fewer bytes than the uncached expanded structure.

[Reproduce a single model or the full study](REPRODUCE.md) ·
[Split means](recorded/comparison.csv) · [Per-seed results](recorded/per-seed.csv) ·
[Native trials](recorded/deployment-all.json) · [Source and credits](NOTICE.md)

Open [explore.html](explore.html) locally to rotate the cuboids, inspect
the diameter section and change the byte or the sphere layout. The viewer
works offline. It shows each codebook in its own coordinate units.

## What the byte represents

Take two endpoints at (−r, 0, 0) and (r, 0, 0). At a point (a, b, c)
the dot product of the vectors to the endpoints is a² + b² + c² − r².
It vanishes on the sphere. The eight sign choices of a positive triple
are the corners of a cuboid. Multiplying all three coordinates by the same
positive factor preserves its directions and scales its radius.

A byte reserves three bits for signs and five bits for a shape. This
gives 32 positive shapes across **all** radii. For example, in the first
six-sphere layout, `01001011` selects (16, −28, −16) at radius 36.
Its ray includes (8, −14, −8) and (48, −84, −48). Projecting all those
points onto a single sphere would erase the scale. The code keeps it.

In the [rebalanced layout shown in the animation](../../GUIDE.md#13-six-spheres),
`01001011` selects (24, −48, −48) at radius 72. Both layouts use the
same six radii but allocate the 32 shapes differently. Decoding the byte
requires the matching table. Only the four most recent input positions use
these triples. The first twelve use shared projections.

| Variant | Radii in exported units | Positive shapes per sphere | Distinct signed rays |
| --- | --- | --- | ---: |
| `radial2` | 36, 108 | 12, 20 | 160 |
| `radial3` | 36, 72, 108 | 10, 10, 12 | 96 |
| `six` | 18, 36, 54, 72, 90, 108 | 5, 5, 5, 5, 6, 6 | 48 |
| `rebalanced` | 18, 36, 54, 72, 90, 108 | 1, 2, 3, 6, 8, 12 | 96 |
| `six18` | 7, 14, 21, 42, 84, 126 | 5, 5, 5, 5, 6, 6 | 48 |
| `linear32` | √14 × (2, 8, 14, 20, 26, 32) | 5, 5, 5, 5, 6, 6 | 48 |
| `power32` | √14 × (1, 2, 4, 8, 16, 32) | 5, 5, 5, 5, 6, 6 | 48 |

The 32× pair uses the same directions, the same outer radius and
integer coordinates. Even spacing beat doubling in six of eight paired
runs. For the most recent character position, the doubling model used
the outer sphere for 15,097 of 16,384 weight triples across seeds.
The two innermost spheres together accounted for only one triple.

That observation motivated the exploratory `rebalanced` layout. It
spends more shapes on the outer spheres while keeping the six radii and
all 256 code values. It beat `radial3` in five of eight runs. The two
split averages point in opposite directions. The three-sphere
`outward` variant instead multiplies the newest two positions by 5/4.
It reduced the fraction on the largest radius at the newest position
from 91.9% to 82.3%.

See the [shape definitions](scale_code.py), [two- and three-layer variants](layers.py),
[six-sphere fits](recorded/outward/six.json), [rebalanced fits](recorded/outward/rebalanced.json)
and [outward fits](recorded/outward/training.json).

## Training and quality

All runs use the same [Tiny Shakespeare corpus](NOTICE.md), a 65-character
alphabet, a 16-character context, 48 embedding channels and 128 hidden units.
The first 12 positions use one shared projection per group of three channels.
The rows (−1, 2, 2), (2, −1, 2) and (2, 2, −1) cycle with position.
The shared scalar gains take four bits for the first four positions and
five bits for the next eight. Only the **last four** positions use the
one-byte triple alphabet under comparison. They have 8,192 triples.

Each five-epoch fit uses Adam, 1,024 examples per batch and quantized
forward passes from the beginning. Three seeds (801–803) hold out the
last tenth of the text. Five seeds (1401–1405) hold out the first tenth.
Training and evaluation windows stay within their respective segments.
The two splits share training text. Follow-up choices were informed by
earlier results on this corpus.

Lower bits per character (BPC) means better predictions. Losses are
means per split. Median archive sizes include the full model, frequency
tables and headers across eight seeds. The dense row is trained separately.

| Variant | Packet bytes | Median archive bytes | Last tenth BPC | First tenth BPC |
| --- | ---: | ---: | ---: | ---: |
| Dense | 110,203 | — | 2.5778 | 2.4220 |
| `recent4` | 44,667 | 35,623 | 2.5576 | 2.4168 |
| `axis4` | 44,667 | 37,136 | 2.5384 | 2.4150 |
| `fixed` | 34,811 | 26,737 | 2.6375 | 2.5128 |
| `integer` | 34,811 | 26,776 | 2.6045 | 2.4723 |
| `free` | 34,811 | 26,804 | 2.6141 | 2.4929 |
| `double` | 34,427 | 26,346.5 | 2.6141 | 2.4906 |
| `triple` | 34,427 | 26,387 | 2.6043 | 2.4677 |
| `two-or-three` | 34,427 | 26,626 | 2.6387 | 2.5151 |
| `axis3` | 34,427 | 26,293.5 | 2.6004 | 2.4681 |
| `radial2` | 34,427 | 25,974 | 2.6063 | 2.4905 |
| `radial3` | 34,427 | 25,834.5 | 2.5998 | 2.4793 |
| `outward` | 34,427 | 26,076 | 2.5986 | 2.4680 |
| `six` | 34,427 | 25,607.5 | 2.6279 | 2.5067 |
| `rebalanced` | 34,427 | 25,924.5 | 2.5979 | 2.4814 |
| `six18` | 34,427 | 25,545.5 | 2.6195 | 2.4952 |
| `linear32` | 34,427 | 25,736.5 | 2.6159 | 2.4837 |
| `power32` | 34,427 | 25,208 | 2.6235 | 2.4955 |
| `grid332` | 34,427 | 26,257.5 | 2.5848 | 2.4547 |

Three spheres beat two on seven of eight seeds. The 32× doubling model
gave the smallest median archive and worse prediction loss than three
spheres in every run. The ordinary `grid332` allocates 3, 3 and 2 bits to
the three coordinates. Both `recent4` and `axis4` retain 18 bits per recent
triple. The latter uses ordinary coordinate projections for old positions.
The `fixed`, `integer` and `free` variants store four learned books of 32
shapes, adding 384 bytes. The [axis tests](recorded/layers.json) vary
the coordinate multipliers independently.

## Exact recovery, speed and memory

The 34,427-byte packet contains 3,193 bytes for the header, alphabet
and embedding, 14,336 bytes for shared gains, 8,192 bytes for recent
triples and 8,706 bytes for biases and the output weights. A second,
lossless [rANS pass](compact.py) compresses the packet. The expanded
reference is the integer model trained with each constraint. Different
fits can have different accuracy even when their own files round-trip
perfectly. Floating-point training parameters and Adam state are outside
this representation.

[Verification](check_deploy.py) compared **1,043,858,790 held-out integer
scores** across 18 variants and eight seeds. The training forward pass and
native paths matched the expanded model via score-array SHA-256 digests.
Each expanded file matched its recorded digest. Greedy and temperature-one
sampling also agreed across the expanded, compressed and cached execution
paths for the same model and seed.

On one Apple M1 Max CPU core, 16 real prompts each generated 128 successive
characters one at a time. Each of 12 trials used a shuffled execution order
and its reverse. The ratios below are medians of paired ratios, then
medians over seeds for the rebalanced model.

| Installed runner | Model structure bytes | Sampled speed vs expanded |
| --- | ---: | ---: |
| Expanded | 110,672 | 1.00× |
| Expanded with recent cache | 152,656 | 1.20× |
| Compressed, uncached | 64,640 | 1.58× |
| Compressed, cached | 103,504 | 2.09× |

The four-position cache takes 4 × 65 × 128 × 2 = 66,560 bytes. With
this cache, greedy speed was 2.83× the uncached expanded reference. The
fast structure saves only 6.5% of the installed bytes compared to that
reference. Temporary buffers, program code and process overhead are extra.
The cache grows with vocabulary size and hidden width. The current runner
[centers out-of-range columns](grids/METHOD.md#exact-cache-centering)
when loading a model. It falls back to uncached execution if any column
spans more than 65,535 integer units.

Median setup over 21 paired trials took 12.3 µs from the expanded bytes,
21.6 µs from the compact packet and 99.1 µs from the archive, all already
in memory. The estimated median break-even was 16 sampled characters
from the packet and about 150 from the archive. Python archive encoding
took 13.0 ms. Disk access and process startup were excluded. The results
cover this small CPU workload only.

## A separate test on already trained weights

A frozen `recent4` checkpoint has 64³ = 262,144 possible six-bit triples.
Assigning each to its closest corner and encoding its exact rank inside
that region preserves every bit. A two-field table with eight bytes per
triple takes 2 MiB for either three or six spheres. The corresponding
eight-bit coordinate table would take 128 MiB at the same entry size.
The newly trained one-byte models above never use this large table.

In [the SSD test](recorded/ssd.json), all 8,192 triples of seed 801 were
restored in each trial on the internal APFS SSD. All paths recovered
the same 44,667-byte packet. The following times cover one restoration.

| Access pattern | Median |
| --- | ---: |
| Already in RAM | 0.767 ms |
| Warm file mapping | 0.742 ms |
| One sequential read plus decoding | 1.790 ms |
| First use of a mapping, excluding map creation | 6.336 ms |
| Uncached single 16 KiB block, 8,087 reads | 351.221 ms |

Both warm conditions had 21 alternating trials. The other three had
five fresh files per condition and no global cache flush. Each of the 15
fresh runs started with zero resident pages according to `mincore`.
Device caching remains possible. All 128 pages were needed, and all
became resident after first use of the mapping. Sequential loading
followed by releasing the table worked well for this access pattern.

For a fixed shape, sign, x and y, the allowed z values form an interval.
Subtracting the squared distances to two shapes cancels the common
quadratic term. The remaining linear inequalities on z intersect in
a single interval. The [row encoder](cell_rows.py) checks contiguity and
shares unsigned rows across reflections. The [decoder](cell_rows.cpp)
uses the row ranges, a start per signed x group and a 65-entry cumulative
frequency array.

| Ordering | Native lookup bytes | Seed 801 index on disk | Warm decode |
| --- | ---: | ---: | ---: |
| Direct x, y, z | 130 | 0 | 0.500 ms |
| Three spheres | 43,023 | 42,937 | 0.817 ms |
| Six spheres | 42,364 | 42,278 | 0.815 ms |
| Six spheres, doubling | 32,384 | 32,298 | 0.834 ms |
| Six spheres, more outer directions | 45,042 | 44,956 | 0.816 ms |

The index includes a 44-byte header. The 130-byte cumulative array
comes from counts in the packet. Building and auditing the index still
uses the full table offline. The audit tested both endpoints of every
triple interval for each of five orderings and eight models. All 40
restorations matched. Times are medians over checkpoints of 21 shuffled,
warm native decodes each. See [measurements](recorded/cell-rows.json).

All orderings produced identical lengths per seed because they use the
same underlying probabilities. For example, 44,150 bytes plus a 42,278-byte
six-sphere index costs **86,428 bytes**. Ordinary coordinate ordering gave
44,150 bytes with no separate index. Archiving the full original packet
with [the section-wise codec](recorded/compact.json) gave 35,589 bytes
by also compressing the other fields. For these frozen weights, statistical
coding reduced the file size. The geometric ordering gave no additional
storage benefit.
