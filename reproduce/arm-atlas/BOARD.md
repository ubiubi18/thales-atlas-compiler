# ULX3S serial validation for the Thales byte model

**Status — simulated, placed, routed and packed. The physical board test is open.** No physical FPGA was used for these results. The M1 Max and Raspberry Pi 4 ran CXXRTL simulations of the same top-level designs. The timing figures below come from simulation and static timing analysis. There are no measured USB transfer rates, FPGA clock measurements or energy results.

[Run the hardware check](BOARD-TEST.md) · [Rebuild the images and reproduce the simulations](BOARD-BUILD.md) · [Timing summary](results/board-summary.csv) · [Notices](NOTICE.md)

This page covers the original three designs. A [fourth design](PACKED.md) packs the reply losslessly and takes 35.97 ms per position in the same simulated feedback run.

## What changes on a real serial interface?

In the simulation, a complete pass through the eight Thales linear maps takes **41.66 ms with CPU scaling**, down from **94.22 ms** for the original design. The pin simulation runs the UART at 1 Mbaud. The arithmetic pipeline accounts for less than 0.1 ms in each case. Reducing the bytes sent over this slow interface explains most of the difference.

| Path | Host → FPGA | FPGA → host | Core clocks | Simulated serial time | Including setup for 64 positions |
|---|---:|---:|---:|---:|---:|
| Original | 4,160 B | 5,232 B | 2,208 | 94.216 ms | 6.458 s |
| Reuse inputs | 704 B | 5,232 B | 2,216 | 59.656 ms | 4.246 s |
| Reuse inputs, scale on CPU | 704 B | 3,440 B | 2,176 | 41.663 ms | 3.077 s |

The first four numeric columns describe one model position. The last column includes a single identification, parameter upload, second identification and 64 positions. The simulated serial time includes all eight request and reply frames, line timing, control and compute clocks. It excludes configuration, host computation, USB buffering, driver scheduling and any gaps between host requests. The setup costs 428.16 ms for the first two designs and 410.24 ms for the receiver. Pin times follow the clock count from the first request bit through the last response stop bit. Each model position waits for the full result of one matrix before supplying the next.

**The 2.26× ratio applies to this simulated serial exchange.** Including the initial upload, the ratio over 64 positions is 2.10×. The corresponding core-only ratio is 2,208 / 2,176 = 1.015×. Even at the modeled rate, the optimized UART path could return at most about 24 positions per second before host overhead. A position here represents a byte in the small [AN model](AN.md). The [Qwen3 ARM measurements](LOCAL.md) use a different model and different units.

The earlier [8-bit link experiment](FEEDBACK.md) assumed two independent, continuously available directions delivering eight bits each clock. This design uses framed serial traffic and a full output buffer. The original and revised design both use the same serial protocol. Eight pairs of headers and checksums cost 128 bytes and eight cycle counters add another 16 bytes. The earlier logical totals of 9,248 and 4,000 bytes therefore become 9,392 and 4,144 bytes.

## What was checked

* **Correctness at the pins.** The C++ harness drives only the clock and serial input, then decodes TX. Three generated cases cover random signed bytes, signed extremes and zeros. Three independent AM captures use trained weights. Every case verifies all 896 returned integers in order. The Python reference decodes the weight fields and computes the projections directly, independent of the hardware generator.
* **Recovery.** The simulator exercises a missing stop bit, a truncated header and timeout, an invalid length, out-of-order maps, corrupted parameters and input frames, a reload mid-pass and identification with ±1% request timing variation. The client also rejects mismatched tags, truncated responses and invalid checksums. Only a complete, verified parameter upload arms the engine after a failed load.
* **Model feedback.** Each design processes two 32-position sequences. Each starts with 16 supplied bytes. The next 16 inputs come from the preceding predictions. The host supplies normalization, attention, the KV cache, activations and final vocabulary projection. All 512 linear calls use the simulated serial link. Only after generation does the verifier open the [previously checked Amaranth capture](FEEDBACK.md#closed-loop-verification). All 57,344 restored integers and 16,384 FP32 logits per design and host must match byte for byte. The previous capture has its own PyTorch check, with small numerical differences relative to PyTorch.
* **Host interface.** Each machine also runs a local pseudo-terminal backed by the pin simulator. The test makes 12 exchanges, exercises fragmented returns and checks 896 values. The simulator then interrupts a second upload halfway through the weights and checks that a subsequent projection is rejected. The Linux PTY accepted a nominal 1 Mbaud setting. macOS PTYs reject the custom speed ioctl, so the Mac PTY used 115,200. A PTY passes bytes in memory. These tests provide no serial speed measurement. In both tests, the CXXRTL pins still run at 25 clock periods per bit.
* **Coverage limits.** The simulation runs the register-transfer design before technology mapping. The separate route and configuration checks cover tool completion, pin assignment, static timing and a byte-exact configuration unpack/repack. They cannot establish gate-level equivalence, signal integrity, reliable power-up, sustained USB throughput or physical operation.

[Pi records](results/pi4/board-live.csv) · [Mac records](results/m1/board-live.csv) · [Synthetic trials](results/m1/board-synthetic.csv) · [Captured inputs, aggregate results](results/m1/board-captured.csv)

## Complete device builds

The provisional target is the [ULX3S v3.0.x](https://github.com/emard/ulx3s/tree/6a92cec6b177191c5b0f80e260013a1f8ec147dd) with a Lattice **LFE5U-85F-6BG381C**. The design uses [three pin assignments](code/board_pins.lpf) from the [board reference](https://github.com/emard/ulx3s/blob/6a92cec6b177191c5b0f80e260013a1f8ec147dd/doc/constraints/ulx3s_v20.lpf). G2 receives 25 MHz. M1 receives from the FT231XS and L4 transmits to it. The FPGA has a single clock domain. The firmware does not access the board's flash.

| Build | Multipliers | Block RAMs | Combinational cells | Flip-flops | Estimated MHz, median of three routes |
|---|---:|---:|---:|---:|---:|
| Original | 24 | 22 | 3,322 | 4,357 | 94.45 |
| Reuse inputs | 24 | 21 | 3,705 | 4,374 | 91.70 |
| Reuse inputs, scale on CPU | 20 | 19 | 3,447 | 3,695 | 93.13 |

All nine routes met the 25 MHz constraint. **The images use the 25 MHz clock.** The higher estimates show timing headroom for the internal register paths. The actual design has no PLL multiplying that clock. The full builds include the UART, checksum logic, protocol controller and input/output buffers, so these resource counts differ from the earlier isolated core builds. Placement seed 1 was chosen in advance for every configuration file. Each file was unpacked and repacked and the bytes compared.

The [offline loader comparison](BOARD-LOADERS.md) found identical configuration payloads and ECP5 device IDs on both hosts for every seed-1 image. The test read files only.

[Individual routes and image digests](results/m1/board-routes.csv) · [nextpnr reports](results/m1/board-reports.json) · [Top level](code/board_engine.py) · [Serial logic](code/board_uart.py)
