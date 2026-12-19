# Sending less data through the eight linear maps

**In the 8-bit-per-direction link model, the Thales path took 4,096 cycles, down from 6,112.** The same changes gave the same cycle count with evenly spaced directions. Dense Q8 took 3,372 cycles. The useful change here is where data is reused and where the scale is applied. These measurements do not establish an advantage from circle geometry.

This is a follow-up to [AM](AM.md) on the tiny [AN byte models](AN.md), independent of Qwen3. The Pi 4 and M1 Max ran clocked simulations. The Mac also ran placement and routing. CPU unpacking times were measured on the two machines. **There was no FPGA board, measured host link or end-to-end hardware throughput test.**

## The two changes

1. **Keep the input vector on the device.** A 16-row tile previously received the same vector up to twelve times. A 64 × 16-bit memory now captures each vector as the first tile reads it. Later tiles read the buffer directly. The ready signal tells the producer when it can send another pair of signed bytes. Each model position needs 320 external pairs instead of 2,048. The core still consumes 2,048 pairs. Storage costs 128 logical bytes. Replay adds one clock of latency.
2. **Apply one fixed row gain at the receiver.** Each Thales or evenly spaced row produces a signed 30-bit integer. Its unsigned 16-bit scale is constant across positions. Sending the integer and applying the same scale on the host recovers the full 46-bit product exactly. Q8 uses 23 instead of 39 bits. The host keeps 896 gains (1,792 bytes) and performs 896 integer multiplications per position. Grouped Q4 has a separate gain per group of 16 weights. Moving just one gain per output row would change that calculation, so Q4 keeps its on-chip group scaling.

For example, the Thales matrix path previously moved 4,096 input bytes and 5,152 output bytes per position. Input reuse alone lowers the total from 9,248 to 5,792 bytes. Moving the gains reduces the result to **640 + 3,360 = 4,000 bytes**. That is a 56.75% reduction in logical payload. Packing, framing, one-time programming, control and host operations have separate costs.

## Modeled link time

The [link test](code/feedback_link.py) runs each circuit on the same captured AM inputs for one position of its model and checks all 896 returned values. It waits for the full result of one matrix before starting the next. The two directions have equal, independent bandwidth. The testbench supplies the first pair after its 16 bits arrive. Output pairs enter a modeled queue after the producing edge. The queue drains on the next clocks, including while the circuit is working. There is no header or per-word padding. A source must respect ready. The consumer must accept every output strobe.

| Model, 8 bits per clock each way | Original | Input reuse | Reuse + receiver gains | Peak output queue for last available path |
|---|---:|---:|---:|---:|
| Dense Q8 | 5,388 | 5,096 | 3,372 | 193 B |
| Grouped Q4 | 4,896 | 4,544 | Inapplicable | 457 B |
| Thales | 6,112 | 5,904 | 4,096 | 361 B |
| Even directions | 6,112 | 5,904 | 4,096 | 361 B |

![Time spent waiting for the return link](results/receiver.svg)

The Thales row needs 33.0% fewer modeled clocks (1.49× at equal clock speed). At 16 bits per direction, **input reuse alone was slightly slower**, 3,116 cycles versus 3,108. The receiver version took 2,360. At 2 bits the respective counts for original, reuse and receiver were 24,136, 23,280 and 16,072. Speed depends on available link bandwidth and return width. The queue, serializer, physical transport and CPU are outside the routed design. Queue sizes report the peak occupancy in the simulated schedule, rounded up to bytes. A real interface would also need framing, sufficient buffering and timing closure.

[All widths and modeled waiting times](results/receiver-links.csv) · [Raw link trials](results/m1/feedback-link.csv)

## Host cost

| Host | Model | Full product | Unpack and restore | Median paired change |
|---|---|---:|---:|---:|
| Pi 4 | Dense Q8 | 2.616 µs | 2.277 µs | -0.402 µs |
| Pi 4 | Thales | 2.993 µs | 2.607 µs | -0.060 µs |
| Pi 4 | Even directions | 2.609 µs | 2.593 µs | -0.039 µs |
| M1 Max | Dense Q8 | 0.407 µs | 0.502 µs | +0.095 µs |
| M1 Max | Thales | 0.139 µs | 0.217 µs | +0.079 µs |
| M1 Max | Even directions | 0.136 µs | 0.214 µs | +0.078 µs |

These are median times for unpacking one position of 896 values in a warm local C++ loop. Each pair of trials uses the same outputs. One path reads the full scaled signed value. The other reads the narrow value and restores its scale. Both write signed 64-bit results. Eight paired rounds alternate the order. Each timed pass covers 32 repetitions of the 64 captured positions. Both paths verify all 57,344 final values against the captured results after each trial. The little-endian fixture is packed once outside the timed section and passed through a pipe. These costs exclude reading from a real link, synchronization with the accelerator, final activation scaling and the rest of the model.

The paired change is the median of within-round differences. On the shared Pi, Thales restoration won six rounds but lost two by larger margins. Its geometric mean speed ratio was 0.992×. The Pi data support a similar CPU cost for both paths. On the Mac the extra step added about 0.079 µs per position.

[Receiver times](results/receiver-host.csv) · [Pi trials](results/pi4/receiver-host.csv) · [Mac trials](results/m1/receiver-host.csv) · [C++ implementation](code/receiver.cpp)

## Closed-loop verification

The [simulation](code/feedback_loop.py) executes two 32-position sequences per model, with the first AN training seed (101). Each sequence begins with a fresh cache and a 16-byte prompt written for the test. The next 16 inputs are greedy predictions from the preceding logits. Every one of the eight linear maps per position takes its input from the live computation. A host program computes embeddings, normalization, activation quantization, attention with cached keys and values, residuals, ReLU and the vocabulary projection. The integer linear results come from the simulated output ports. The reference runs separately, after each full trajectory has been recorded.

| Simulator host | Integer results matching reference | Top choices | Feedback inputs | Largest absolute logit difference |
|---|---:|---:|---:|---:|
| M1 Max | 229,376/229,376 | 256/256 | 128/128 | 1.33514e-05 |
| Pi 4 | 229,376/229,376 | 256/256 | 128/128 | 1.33514e-05 |

Each host produced 2,048 matrix calls across the four designs. PyTorch independently verified the integer computation on the submitted activation codes and evaluated the full causal model from its input sequences. The 65,536 logits per host had small floating-point differences from the PyTorch reference. All four models gave matching input, activation-code and integer-output hashes between hosts. The FP32 logit hashes also agreed across machines for all four models.

For the three row-scaled designs, moving the gains to the CPU preserved every input, quantized activation, integer result and output logit byte for byte relative to on-device scaling on that host. This covers 172,032 integer results and 49,152 logits per machine.

This checks arithmetic and feedback on a small sample. It cannot measure general language quality. See [AM quality results](results/m1/am-bank-quality.csv) for the held-out comparison across five seeds. The receiver experiment changes the location of exact integer multiplication. The earlier quantization and approximation errors relative to the trained models remain.

[Verification summary](results/feedback-verification.csv) · [Pi sequences](results/pi4/feedback-loop.csv) · [Mac sequences](results/m1/feedback-loop.csv) · [Pi receiver](results/pi4/receiver-loop.csv) · [Mac receiver](results/m1/receiver-loop.csv)

## Hardware budget and timing

| Design | Multiplier blocks | Block RAMs | Median estimated MHz | Clocks for eight dependent maps with immediate transport |
|---|---:|---:|---:|---:|
| Q8, reuse | 36 | 30 | 111.58 | 2,192 |
| Q8, receiver | 32 | 29 | 110.89 | 2,152 |
| Q4, reuse | 18 | 19 | 117.98 | 2,200 |
| Thales, reuse | 24 | 18 | 121.14 | 2,216 |
| Thales, receiver | 20 | 17 | 121.71 | 2,176 |
| Even, reuse | 24 | 18 | 119.18 | 2,216 |
| Even, receiver | 20 | 17 | 121.91 | 2,176 |

All 21 new out-of-context routes (three placement seeds per design) met the 100 MHz constraint on the ECP5 85K model, speed grade 6, CABGA381. The input buffer cost 185 extra combinational cells and 44 flip-flops on Thales. Moving the gain to the host removes four multiplier blocks and one block RAM relative to input reuse. Programming the Thales weight store takes 12,288 cycles with the receiver versus 12,736 with on-device gains. The comparison assumes one setup transfer per clock and a drained circuit during programming. The same parameter data must be available to the system.

The table counts simulated clocks waiting for each matrix to finish, with no delay assigned to host work. A continuous replay of recorded Thales input vectors takes 2,069 cycles with reuse. Real dependencies require a wait after each of the eight matrices, giving 2,216 clocks before adding transport. The separate link table includes transfer stalls. Neither table includes CPU work or predicts generated tokens per second. Output timing and input readiness are also checked in three separate replays, including one with 38 input gaps. The original and revised replay output hashes match.

[Reuse costs](results/feedback-costs.csv) · [Receiver costs](results/receiver-costs.csv) · [Reuse timing reports](results/m1/feedback-reports.json) · [Receiver timing reports](results/m1/receiver-reports.json) · [Reproduction](FEEDBACK-REPRODUCE.md) · [Licenses](NOTICE.md)
