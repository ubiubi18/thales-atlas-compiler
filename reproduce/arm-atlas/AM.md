# AM · Sharing projections in a small FPGA design

We designed synchronous circuits for the eight linear matrices of the AN byte models. The Pi 4 and M1 Max ran the same clocked Amaranth simulations. The Mac also ran synthesis, placement and routing for an ECP5 LFE5U-85F, speed grade 6, package CABGA381. **All clock rates are tool estimates.** There was no physical FPGA, power measurement or board-level timing test.

[Arithmetic cores](code/am_rtl.py) · [Memory and scales](code/am_bank.py) · [Numerical model](code/am_data.py) · [Resident weight model](code/am_bank_data.py) · [Routing](code/am_route.py) · [Run instructions](REPRODUCE.md#am)

## The arithmetic

Each accepted cycle takes two signed 8-bit activations and updates 16 different output rows. The direction circuit reads the two-bit choice of an orthogonal frame. With the frame vector (a,b) it computes two shared projections.

```text
p0 =  a × x + b × y
p1 = -b × x + a × y

For each of 16 lanes
    p = either p0 or p1 according to its selection bit
    sum += signed_coefficient × p
```

The frame table uses the axes defined in [AN](AN.md), scaled by 16,384 and rounded to the closest integer. The hardware implements four coefficient lookups as constants, with a sign and swap for the other four. Each input record has 16 signed 8-bit coefficients, 16 selection bits and one two-bit frame index, totaling 146 bits. There is no runtime trigonometry. Each frame shares the cost of the two projections across the 16 lanes.

For example, (12,5)/13 and (−5,12)/13 applied to inputs (2,3) give 3 and 2 in exact arithmetic. A lane can multiply either value by its learned coefficient. This illustration uses the exact rational axes. The circuit uses their fixed-point approximations.

The wide variant carries 14 fractional bits through the products. The 17-bit variant keeps eight fractional bits after projection. The nine-bit version rounds to a whole number. Both rounded variants use nearest rounding with ties away from zero. The accumulators use 36, 30 and 22 signed bits respectively for up to 64 input pairs. Evenly spaced axes provide the geometric control.

## The stronger Q4 control

The simple Q8 and Q4 implementations perform two independent products per lane. Both inferred 32 multiplier blocks. After inspecting this result, we added a Q4 control that exploits common activations across adjacent output lanes. Two signed four-bit codes a and b are packed as a + 4096b. A single multiplication by signed x produces ax + 4096bx. The signed low 12 bits recover ax. The high arithmetic shift plus one when the low half is negative recovers bx. The packed operand fits in 17 signed bits.

The packed Q4 tile needs 16 hardware multipliers, compared with 20 for the rounded directional tiles. All 65,536 combinations of the two four-bit codes and an eight-bit activation were checked in clocked simulation. The circuit also handles the second activation of each pair. The group Q4 path returns a partial sum after eight pairs because each block of 16 weights has a separate scale.

## Arithmetic-only results

| Design | Multiplier blocks | Weight bits per cycle | Output delay in edges | Median estimated MHz | Test bits per byte |
|---|---:|---:|---:|---:|---:|
| Dense Q8 | 32 | 256 | 3 | 108.08 | 2.57306 |
| Dense Q4 | 32 | 128 | 3 | 108.74 | 2.65066 |
| Packed Q4 | 16 | 128 | 5 | 128.57 | 2.65066 |
| Thales wide | 36 | 146 | 6 | 106.09 | 2.68643 |
| Thales 9 | 20 | 146 | 6 | 124.81 | 2.68705 |
| Thales 17 | 20 | 146 | 6 | 123.49 | 2.68643 |
| Even 17 | 20 | 146 | 6 | 120.61 | 2.69044 |

Delay counts clock edges from the last accepted pair to a completed partial or row sum. No memory or output scale unit is included in this first table. Quality comes from software inference with dynamic activation quantization and the same projection arithmetic, followed by the stored model scales. The Q4 variants are numerically identical. They share one quality measurement. Looking solely at these multiplier counts overlooks the different number of scales.

[Core summary](results/am-summary.csv) · [All placement seeds](results/m1/am-routes.csv) · [Raw reports](results/m1/am-reports.json) · [Test scores](results/m1/am-quality.csv) · [Pi simulation](results/pi4/am-rtl.csv) · [Mac simulation](results/m1/am-rtl.csv)

## Resident weights and scales

The second circuit stores the linear maps and their scales in on-chip block RAM. It has a 32-bit programming interface. Each 32-bit portion of a weight word is staged, followed by a commit cycle. Two scale codes share one programming word. Inputs stream in at one signed byte pair per valid cycle. A complete replay processes 65,536 weights, grouped as 2,048 input pairs of 16 lanes each. Outputs emerge two lanes per valid cycle. The first two replays run back to back with no reload. The third injects 151 gaps. The interface requires in-order input, a consumer that accepts each output as it arrives, and a drained circuit during programming.

There are 896 output rows across these matrices. The row-wise models use 896 unsigned 16-bit scale codes with 22 fractional bits. The grouped Q4 model uses 4,096 codes with 18 fractional bits. The replay verifies range before encoding. The group codes represent all recorded FP16 scales exactly. The row scales are rounded, so their effect is measured again. Two parallel units handle the scales as new inner products enter the arithmetic pipeline. Each Q4 output lane accumulates its scaled partial sums before emitting a row.

At a fixed precision of 16 bits per scale, the Q8 block holds 67,328 useful bytes, the packed Q4 block 40,960 and the directional block 39,168. This is the on-chip linear payload, excluding RAM granularity, the constant direction logic, programming padding, embeddings and the rest of the model. The AN file sizes include other tensors and FP32 row scales. File sizes and physical block counts answer different questions.

The first timing reports put a scale memory read and multiplication on the same long path. The second version registers the memory output. For wide row totals we also split the signed operand into low and high halves, register the two products and add the shifted high half in a separate cycle. This adds one clock for grouped Q4 and two for the others. Both versions use identical weights, scales and inputs.

[Original memory design](results/am-bank-summary.csv) · [Revised pipeline](results/am-pipe-summary.csv) · [Revised simulator on the Pi](results/pi4/am-pipe-rtl.csv) · [Revised simulator on the Mac](results/m1/am-pipe-rtl.csv) · [Timing reports before](results/m1/am-bank-reports.json) · [Timing reports after](results/m1/am-pipe-reports.json)

## Timing with resident weights

| Version | Initial → revised median MHz | Revised range in MHz | Setup cycles | Replay cycles | Estimated setup µs | Estimated replay µs |
|---|---:|---:|---:|---:|---:|---:|
| Dense Q8 | 60.24 → 109.84 | 105.20–111.37 | 18,880 | 2,065 | 171.88 | 18.80 |
| Packed Q4 | 68.86 → 111.14 | 110.50–119.76 | 12,288 | 2,066 | 110.57 | 18.59 |
| Thales 17 | 60.11 → 121.95 | 121.14–122.44 | 12,736 | 2,068 | 104.44 | 16.96 |
| Even 17 | 59.09 → 118.02 | 114.72–121.89 | 12,736 | 2,068 | 107.91 | 17.52 |

Each time estimate divides a simulated cycle count by that design’s median routed MHz. Setup is separate and assumes a ready programming word on every cycle. Replay starts with the first activation pair and ends with the final output pair. There are 2,048 input cycles and 17–20 cycles of pipeline delay. Back-to-back replays can receive a new sequence of input pairs every 2,048 cycles, subject to data availability. Real layers also need the results of earlier computations.

All twelve initial routes missed 100 MHz. All twelve revised routes met it in the tool. At that common clock the packed Q4 replay takes 20.66 µs and Thales takes 20.68 µs. At the separate median frequency estimates, Thales takes 8.8% less time. This difference is sensitive to physical placement. The Thales and even-direction ranges overlap. The experiment does not identify a special timing property of the circle.

The memory-backed Thales version saves 1,792 useful bytes (4.38%) and one physical RAM block against packed Q4, while requiring 24 multipliers versus 18. The Q4 version scores 0.0358 bits per byte better. One design favors less memory per tile and the other favors fewer multipliers and higher language quality. None of these microsecond figures measures time per generated token.

## Scope of verification

* **Functional simulation.** Each arithmetic implementation processed 40 real tiles from the five AN seeds and all eight linear maps, plus 56 boundary and randomized tiles. The tests cover adjacent frames and invalid input cycles. The additional packed Q4 sign test covers 8,192 one-cycle tiles. The 141,824 outputs on each host are checked against scalar integer arithmetic. The real cases are also checked against the vectorized numerical model before simulation.
* **With RAM and scaling.** Each version loads all eight matrices of the first training seed. We replay three captures of the layer inputs for positions 0, 17 and 63 of the first test window. Each pass checks all 896 outputs, their order and the exact clocks on which they appear. There are 10,752 comparisons per version per machine, plus verification of every output-valid strobe. The replay feeds each matrix its own captured input. A complete transformer requires the operations between these matrices.
* **Quality.** On the M1 Max, a separate software model evaluates all 1,291,968 test positions per seed with all eight maps replaced. It quantizes each activation vector using its absolute maximum divided by 127. The integer dot products and scale products use enough significand bits to be exact. It then applies the activation scale in FP32. Attention, normalization, embeddings and other non-linear work remain in the original network. The five-seed quality figures are model evaluations with the specified arithmetic. There was no full-model RTL run. [Scaled model results](results/m1/am-bank-quality.csv)
* **Timing.** Amaranth emits RTLIL. Yosys maps to ECP5 primitives. nextpnr uses out-of-context routing at a 100 MHz target with placement seeds 1, 2 and 3. We keep timing misses. The three experiments total 45 routes. Frequencies use the final register-to-register path. No physical pins, board constraints, whole-chip clock distribution, host bandwidth or thermal effects are included. A smaller logic footprint or a higher frequency estimate alone does not establish a faster language model. Simulation checks RTL behavior before synthesis. No gate-level equivalence or physical validation was performed.
