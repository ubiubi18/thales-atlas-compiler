# Can one or two spheres beat a Cartesian grid?

**Two shared spheres beat the original grid on six of eight seeds. The tuned grid beat those same spheres on six of eight.** A single sphere lost all eight pairs to the tuned grid. Stabilizing the codes during training helped both families. On Tiny Shakespeare, start with the tuned grid for a new comparison.

Each recent weight triple gets one byte. Every model has a 34,427-byte
packet. The four recent positions use 8,192 bytes of it. The tests use
a 16-character network trained from scratch on Tiny Shakespeare.
Lower bits per character (BPC) means better predictions.

[Method and reproduction](METHOD.md) · [Per-seed results](per-seed.csv) ·
[All comparisons](comparison.csv) · [Validation fits](validation.csv) ·
[Frozen weights](audit.json) · [Native checks](native.json) · [Sonnets](sonnets.json)

## The comparison that changes the conclusion

The original Cartesian model (`grid332`) used coordinate steps of 16
and the earlier training rule. Keeping the same grid and stabilizing the
codes improved all eight fits. A step size of 18 won the new Cartesian
validation screen. It is the shared control for the two sphere layouts
selected on the same validation text.

| Shared layout | Last tenth BPC | First tenth BPC | Mean over seeds | Sonnets BPC | Median archive bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original Cartesian](../recorded/comparison.csv) | 2.5848 | 2.4547 | 2.5035 | — | 26,257.5 |
| Same Cartesian, stabilized | 2.5752 | 2.4452 | 2.4939 | 2.5085 | 26,230.5 |
| Tuned Cartesian, stabilized | 2.5679 | 2.4419 | 2.4892 | 2.5059 | 26,364 |
| One sphere, radius 129 | 2.5915 | 2.4678 | 2.5142 | 2.5294 | 26,671 |
| Two spheres, radii 63 and 141 | 2.5802 | 2.4474 | 2.4972 | 2.5128 | 26,251.5 |

The one-sphere model lost all eight pairs to the tuned grid. The
two-sphere model's two wins were by less than 0.001 BPC each. Its
largest loss was 0.0212 BPC. The stabilized step-16 grid also had a
slightly smaller median archive and lower average loss than the shared
two-sphere model. Three seeds tested the last tenth, five the first.
Means weight each seed equally. The sonnets are a separate transfer test.

## Why the first designs struggled

**The original radii were too small for many recent weights.** Across
eight reference models with six bits per scalar, the median length of a
triple grew from 69.7 to 98.4, 121.9 and 138.9 as the character got newer.
The old two-sphere design could choose 36 or 108. It used 108 for 15,771
of 16,384 triples at the newest position. Redistributing the directions
alone reduced frozen-weight RMSE from 21.80 to 21.62. Moving to 63 and
141 with ten inner and 22 outer shapes brought it to 16.83.

Even with ideal directions, the best common radius gives RMSE 25.98 and
the best two common radii 14.025. The actual original step-16 grid gave
14.012. Allowing a different optimal pair per checkpoint moved the
two-radius lower bound below the grid error on four of eight models.
This calculation concerns replacing higher-precision triples directly.
A network trained with the constraints can adapt its other parameters.

**The optimizer kept switching codes near the end.** On the last
minibatch, the median numbers of switched triples were 238.5 for one
sphere and 95.5 for two. Gradually favoring the previously chosen code in
the last two epochs reduced both medians to zero. At fixed geometry this
improved mean loss by 0.0363 BPC for one sphere and 0.0194 for two. Both
improved on eight of eight seeds. On the original grid the improvement
was 0.0096 BPC. This change uses no extra inference parameters.

## Using the character position

The decoder knows which position it is decoding. Giving each position
its own radii costs no extra per-triple bits. It does mean the model can
use more than one or two radii overall. Four tables cost 392 bytes of
decoder constants for a layout, compared with 98 for one shared table.

| Layout per position | Last tenth BPC | First tenth BPC | Mean over seeds | Sonnets BPC | Median archive bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| One sphere | 2.5847 | 2.4437 | 2.4966 | 2.5097 | 26,198 |
| Two spheres | 2.5698 | 2.4394 | 2.4883 | 2.5056 | 26,230 |
| Cartesian | 2.5638 | 2.4388 | 2.4857 | 2.5041 | 26,204 |

On validation, one sphere per position led the shared step-18 control by
0.0024 BPC. The lead disappeared on the two original evaluation splits.
Two spheres per position came closer, winning three of eight pairs on
the plays and four of eight on the sonnets against the position-specific
grid. Their mean difference on the plays was +0.0027 BPC. Individual
differences ranged from −0.0122 to +0.0123.

## Can a chord restore the missing lengths?

Two endpoints on a sphere of radius 117 can be close together or far
apart. Their difference gives a range of weight lengths. The shared
32-shape chord table has 31 lengths. The [fitted comparison](../grid_fit.py)
uses the same synthetic distribution for the sphere, chord and Cartesian
controls. These follow-up fits were exploratory.

| Fitted layout | Last tenth BPC | First tenth BPC | Mean over seeds | Sonnets BPC | Median archive bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared sphere, radius 109 | 2.6061 | 2.4801 | 2.5274 | 2.5374 | 26,323.5 |
| Shared pair, 71 and 147 | 2.5799 | 2.4488 | 2.4980 | 2.5106 | 26,376.5 |
| Shared chord | 2.5760 | 2.4466 | 2.4951 | 2.5061 | 26,338 |
| Shared Cartesian | 2.5763 | 2.4449 | 2.4942 | 2.5068 | 26,325.5 |
| Chord per position | 2.5756 | 2.4391 | 2.4903 | 2.5050 | 26,296 |
| Cartesian per position | 2.5716 | 2.4403 | 2.4895 | 2.5046 | 26,300.5 |

The shared chord code split the eight paired runs 4–4 with its fitted
Cartesian control. It did slightly better on the sonnets. Position-specific
chords won three of eight pairs on the plays. Across all eighteen designs,
the position-specific Cartesian grid with steps 10, 14, 16 and 18 had the
lowest mean BPC on both the plays and the sonnets.

## Storage, recovery and speed

All 144 new checkpoints recovered their own integer weights exactly. The
native runs matched 1,043,858,790 held-out integer scores across four
execution paths and both generation modes agreed. On [Shakespeare’s
Sonnets](https://www.gutenberg.org/ebooks/1041), the cached archive and
expanded model agreed on 850,936,320 additional scores. Each frozen fit
scored 90,912 targets after excluding exact matches to 17-character
windows anywhere in Tiny Shakespeare.

The archive kept the full 8,192 bytes of recent codes for 142 of the
144 models. Two step-18 Cartesian models saved five and two bytes there.
Almost all variation in archive size came from other parameters. No
lossless compression of arbitrary pretrained floats follows from these
checks.

Fourteen models each had one column outside the raw int16 range. The
largest individual contribution was 37,836. The widest column spanned
54,900. [Centering at installation](METHOD.md#exact-cache-centering)
made all 144 eligible for the fast path. The installed fast structure
remained 103,504 bytes. The CLI also matched the expanded model after
falling back to uncached execution for a synthetic span of 101,376.

Across thirteen timed layouts, median sampling times ranged from 946 to
966 ns per character on this M1 Max. For two shared spheres, the median
was 966 ns compared with 956 ns for the step-18 grid. The position-specific
pair and grid measured 952 and 954 ns. These small differences do not show
a practical speed advantage for either geometry. Other processes were
active on the machine. Absolute timings should be compared only within
this run. The [per-seed CSV](per-seed.csv) also gives the in-memory setup
times, hashes, accuracy and number of columns that needed centering.

For this network, use the stabilized position-specific Cartesian grid
when prediction loss matters most. For a strict spherical constraint,
the shared 63/141 pair gave the best mean loss of the tested one- and
two-radius layouts on the plays. The smallest median archive was the
stabilized original 36/108 pair at 25,926 bytes, with higher loss.
