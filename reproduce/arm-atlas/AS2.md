# AS2 · Which four-bit design worked best at the Q3 file size?

**Plain4 was fastest on both machines.** At 67,996 bytes, Atlas4 and Plain4 predicted the next byte better than Q3 in this two-layer model. Atlas4 edged Plain4 on average loss by 0.00126 bits/byte. Against Q3 it decoded 16.9% faster on the Raspberry Pi 4 and 24.1% faster on the M1 Max. Both four-bit designs changed where the model spends its bits. These gains over Q3 cannot be attributed to rotations alone.

[Reproduce](AS2-REPRODUCE.md) · [Native results](results/as2-output.csv) · [Earlier AS](AS.md) · [Hardware](REPRODUCE.md#recorded-hosts) · [Attribution](NOTICE.md)

## Greedy generation and prediction quality

| Model | Pi 4 bytes/s | Paired vs Q3 | M1 Max bytes/s | Paired vs Q3 | Test bits/byte ↓ | Next byte correct |
|---|---:|---:|---:|---:|---:|---:|
| Q3 | 16,892 | 1.000× | 145,532 | 1.000× | 2.60797 | 47.6704% |
| Atlas4 | 19,844 | 1.169× | 180,761 | 1.241× | **2.55789** | **48.7724%** |
| Plain4 | **21,146** | **1.250×** | **186,394** | **1.279×** | 2.55915 | 48.7563% |

All three methods round the inputs of each linear map and the final vocabulary projection to signed eight-bit values in groups of 64 (A8). The test scores were measured with this rounding enabled on each CPU. They agree between hosts to the digits shown. These are byte predictions on WikiText-2 raw. The separate [Qwen3 experiment](AU2.md) uses a different model and tokenizer.

* **Speed.** Atlas4 won 60 of 60 paired generation timings on each host. Its per-seed ratios ranged from 1.140× to 1.218× on the Pi and 1.228× to 1.249× on the Mac. Replaying identical input bytes without feedback also favored Atlas4, by 1.160× and 1.259×.
* **Quality.** On each CPU, Atlas4 made 71,185 more correct predictions across five passes over the same 1,291,968 test targets. This is a gain of 1.102 percentage points and a reduction of 0.05008 bits per byte. All five seeds improved on both metrics. Different seeds and devices reuse the corpus.
* **Contribution of the rotation.** Plain4 was 6.9% faster on the Pi and 3.1% faster on the Mac than Atlas4, winning 57 of 60 timings on each. Atlas4 led Plain4 by only 0.016 percentage points and 0.00126 bits per byte on average. Each quality metric favored Atlas4 on three of five seeds. Most of the gain over Q3 was available from the bit allocation and packed arithmetic alone. The normalization precision also differs between these controls.

[Pi timings](results/pi4/as2-output.csv) · [Mac timings](results/m1/as2-output.csv) · [Pi test scores](results/pi4/as2-output-score.csv) · [Mac test scores](results/m1/as2-output-score.csv)

## Where the bits went

Q3 is the row-wise three-bit control from [AS](AS.md), with tied FP16 token and output weights. Atlas4 moves 9,088 bytes out of the token and position tables. That pays for 8,192 bytes of extra linear weight precision, 256 bytes of additional scales and 640 bytes of shared rotation parameters. No padding is needed to equalize the files.

| File component in bytes | Q3 | Atlas3 | Atlas4 | Plain4 |
|---|---:|---:|---:|---:|
| Header | 28 | 28 | 28 | 28 |
| Tied token table including row scales | 32,768 | 32,768 | 25,088 | 25,088 |
| Positions including row scales | 8,192 | 8,192 | 6,784 | 6,784 |
| Normalization gains | 640 | 640 | 640 | 1,280 |
| 65,536 linear coefficients | 24,576 | 24,576 | 32,768 | 32,768 |
| Linear scales | 1,792 | 1,792 | 2,048 | 2,048 |
| Separate rotation parameters | 0 | 0 | 640 | 0 |
| **Complete file** | **67,996** | **67,996** | **67,996** | **67,996** |

Atlas4 and Plain4 have 12-bit token entries, 13-bit positions and one FP16 scale per row in those tables. Their linear maps have a scale per 64 weights. Plain4 uses the remaining 640 bytes for FP32 normalization gains. Atlas3 keeps the Q3 allocation. Each layer has 448 positive scale magnitudes. Its 448 available sign bits carry 160 two-bit frame indices and eight FP16 slopes. The loader extracts the metadata and restores the positive scales.

The packed decoder stores normalization gains as FP32 and drops the file header. That gives Q3 and Atlas4 `67,996 − 28 + 640 = 68,608` active parameter bytes, and Plain4 67,968. These counts exclude the common 65,536-byte key/value cache, scratch space, allocator overhead, loading transients, reference arrays and the benchmark’s other models. They describe the arrays used in the forward pass. Process RSS was not measured for AS2.

## How the geometry works

[Earlier AS](AS.md) used a direction and a scale to represent a weight pair. Atlas4 keeps **both coordinates**. It learns one slope $t$ per pair of input columns, shared by every row of that matrix. The direction $(c,s)$ has unit length and the point $((1+c)/2,s/2)$ lies on the Thales circle with diameter from $(0,0)$ to $(1,0)$.

$$
c=\frac{1-t^2}{1+t^2},\qquad s=\frac{2t}{1+t^2},\qquad
(x,y)\longmapsto(cx+sy,\;cy-sx).
$$

For example, $t=1/5$ gives $(c,s)=(12/13,5/13)$. The input $(2,3)$ becomes $(3,2)$. Applying the same rotation to a weight pair preserves its dot product in real arithmetic before quantization. During training we can therefore choose a frame in which rounding both weight coordinates costs less. At inference we rotate an input pair once and reuse the result for every row. The [encoder](code/as2_model.py) and [ARM implementation](code/as2_storage.hpp) share the same convention.

## Why the output implementation matters

With A8 inside the model, unpacking the 12-bit token table into floating-point values for every output prediction made the packed Atlas4 decoder **slower** than Q3. The [split integer dot product](code/as2_output.cpp) changes that result.

| Vocabulary input | Pi Q3 bytes/s | Pi Atlas4 bytes/s | Paired | Mac Q3 bytes/s | Mac Atlas4 bytes/s | Paired |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 16,351 | 14,979 | 0.915× | 146,133 | 131,116 | 0.900× |
| A8 | 16,892 | 19,844 | 1.169× | 145,532 | 180,761 | 1.241× |

For an unsigned 12-bit code $q$, the signed coefficient is exactly

$$
q-2047=16\big(\lfloor q/16\rfloor-128\big)+(q\bmod16)+1.
$$

This gives a signed high byte and a low nibble. We accumulate two integer dot products and add the sum of input codes once per row. All 256 rows reuse that sum. The split preserves each weight code exactly. Rounding the activation to A8 is lossy. Q3 keeps its FP16 vocabulary weights and receives the same input rounding in the A8 comparison. Against Q3 with the vocabulary input left at FP32, Atlas4 with A8 also won all 60 pairs per host at 1.206× on the Pi and 1.238× on the Mac.

## Controls and repeatability

The exported models also improved before the runtime rounding step. With the vocabulary input left at FP32, A8 on the hidden linear maps alone gave the following held-out scores. The PyTorch columns use the independently decoded files and floating-point activations.

| Model | PyTorch bits/byte ↓ | Correct next byte | Pi A8 linear only, bits/byte ↓ | Mac A8 linear only, bits/byte ↓ |
|---|---:|---:|---:|---:|
| Q3 | 2.60746 | 47.6930% | 2.60791 | 2.60791 |
| Atlas3 | 2.60497 | 47.7423% | 2.60540 | 2.60540 |
| Plain4 | 2.55855 | 48.7634% | 2.55909 | 2.55909 |
| Atlas4 | 2.55720 | 48.7857% | 2.55783 | 2.55783 |

The [earlier Q3 bit-plane kernel and the new table lookup](results/as2-speed.csv) had to produce byte-identical FP32 logits on replay. The [storage study](results/as2-memory.csv) checks unpacked tables, packed positions alone and packed token and position tables against the corresponding warm decoder. The [generation study](results/as2-generation.csv) repeats those comparisons with greedy feedback. The packed A8 output comparison above is a separate interleaved series.

We used the same five [dense parents](results/m1/an-training.csv), training windows and [Q3 controls](results/m1/as-training.csv) as AS. For each of seeds 101, 211, 307, 419 and 523, the three new models received 1,536 AdamW steps on batches of 16 windows of 64 bytes, with equal weight on the target byte and the frozen teacher distribution. Initialization used training activations only. Mean validation bits per byte selected Atlas4 (2.53364) over Atlas3 (2.58106) before test evaluation. We retained the independent Plain4 control (2.53546) and reported all methods. [Training records](results/m1/as2-training.csv) · [Selection](results/m1/as2-choice.csv) · [Test scores](results/as2-quality.csv)

Each native timing uses one CPU thread. A generation run processes 32 successive sequences. Each starts from eight validation bytes, selects 56 further bytes greedily and feeds them back, including a forward pass on the final generated byte. The timer therefore covers 2,048 positions for 1,792 generated bytes. It excludes loading, repacking, verification and file I/O. We report median generated bytes per second and geometric means of paired elapsed-time ratios. Each seed has one warm-up and 12 timed rounds with balanced ordering. These repeated timings share a machine and input fixture. Test quality uses teacher forcing over 20,187 non-overlapping 64-target windows per seed, separately from generation speed.

The results establish a joint win against this particular Q3 layout and implementation on these hosts. They do not establish an advantage over all three-bit formats or transfer to a larger model. For the fastest implementation in this experiment, choose Plain4. Atlas4 gave the lowest average prediction loss at the same file size.
