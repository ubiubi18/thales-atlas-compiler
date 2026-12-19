# A smaller ULX3S reply for the Thales byte model

**Simulated serial time fell from 41.66 to 35.97 ms per position.** The new circuit keeps the same arithmetic and sends each group of 16 results using the fewest signed bits that fit them all. The host restores the sign bits before applying the same gains. The [predictor study](RESONANCE.md) explains why we chose this design.

[Build and reproduce](RESONANCE-REPRODUCE.md) · [Hardware procedure](BOARD-TEST.md) · [Raw comparison](results/packed-summary.csv) · [Notices](NOTICE.md)

## The 64-position feedback run

The M1 Max and Raspberry Pi 4 ran CXXRTL pin simulations of the same top level at a modeled 25 MHz and 1 Mbaud. The host supplied two 16-byte prefixes and fed the next 16 positions of each sequence back from model predictions. Each position involved eight dependent calls, with no gaps for host processing in the pin clock count.

| Design | Bytes per position, both ways | Matrix clocks per position | Simulated ms per position | Simulated seconds for 64 with upload |
| --- | ---: | ---: | ---: | ---: |
| Original | 9,392 | 2,208 | 94.216 | 6.458 |
| Reuse inputs | 5,936 | 2,216 | 59.656 | 4.246 |
| Restore gains on host (`receiver`) | 4,144 | 2,176 | 41.663 | 3.077 |
| Also pack replies (`packed`) | **3,577.31** | **2,176** | **35.973** | **2.713** |

Compared with the receiver, packing saved **36,268 bytes** over the run and **13.66% of simulated serial time** per position. Counting the 410.24 ms setup once gives an **11.83%** reduction for 64 positions. The combined changes since the original design give a 2.62× ratio before setup and 2.38× including setup. The incremental saving depends on the values. A matrix that cannot shrink falls back to the fixed length.

All 57,344 restored integers and 16,384 FP32 logits on **each** host matched the previously checked [feedback trace](FEEDBACK.md#closed-loop-verification) byte for byte. That trace has small differences from PyTorch. The two hosts replay the same cases. No physical FPGA, USB timing, power measurement or end-to-end generation benchmark is involved. These results apply to the small seed-101 Thales byte model. They do not predict Qwen3 throughput.

[Mac feedback](results/m1/packed-live.csv) · [Pi feedback](results/pi4/packed-live.csv) · [Generated cases](results/m1/packed-synthetic.csv) · [Trained captures](results/m1/packed-captured.csv)

## How the circuit works

The [serializer](code/board_packed.py) compares each lane with its sign extension as output pairs enter the existing 96-pair memory. After eight pairs it knows the width of the group. It saves one 5-bit width and adds the payload size to a running count. For example, 16 values in the range −128 to 127 need at most 16 bytes plus their share of the width header. The fixed path uses 60 bytes for the same group.

After a matrix finishes, one extra clock selects packed or fixed length. The serializer reuses that memory and holds each output byte until the UART accepts it. There are no earlier positions to synchronize or retransmit. Each omitted byte removes 251 modeled clocks, including the inter-byte transition. Subtract eight extra decision clocks per position from that saving. See the [wire format](BOARD-TEST.md#wire-format) for the length rule and [host decoder](code/board_data.py) for validation.

## Resource cost

| Target at 25 MHz | Multipliers | Block RAMs | Combinational cells | Flip-flops | Median estimated MHz |
| --- | ---: | ---: | ---: | ---: | ---: |
| Receiver | 20 | 19 | 3,447 | 3,695 | 93.13 |
| Packed receiver | 20 | 19 | 3,781 | 3,842 | 83.72 |

Three constrained routes on the ULX3S 85F target estimated 74.77–88.55 MHz for the fourth design. That leaves room above the target in the tool's timing model. The design uses 334 additional combinational cells and 147 additional flip-flops. The original three designs retain their previous RTLIL hashes. The fourth seed-1 image passed a byte-exact unpack and repack, and [both offline parsers](BOARD-LOADERS.md) agreed on the payload. Physical validation is pending.

[Route data](results/m1/packed-routes.csv) · [Timing reports](results/m1/packed-reports.json) · [99 simulated packet checks and six rejected malformed inputs](results/m1/packed-checks.info)

## Measured CPU work

These are separate scalar C++ microbenchmarks using the same two sequences. Each cell gives the median microseconds per position across eight rounds. The order of the eight codecs rotated each round. Each timed section processed 512 positions. The encode column prices a software sender. The FPGA design performs encoding in the circuit.

| Host | Fixed encode | Packed encode | Fixed decode and restore | Packed decode and restore |
| --- | ---: | ---: | ---: | ---: |
| Raspberry Pi 4 | 10.00 | 25.95 | 13.44 | 14.02 |
| M1 Max | 1.76 | 2.11 | 2.93 | 2.92 |

The Pi decoder added about 0.58 µs per position. The Mac medians differed by less than 0.02 µs. These costs exclude Python, USB, scheduling and the rest of the model. The scalar fixed decoder is a matched control for this codec comparison. Earlier tuned receiver timings used different code.

[All codecs](results/resonance-host.csv) · [Pi trials](results/pi4/resonance-host.csv) · [Mac trials](results/m1/resonance-host.csv) · [Benchmark](code/resonance_host.cpp)
