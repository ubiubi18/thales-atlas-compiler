# Physical checkout of the ULX3S 85F

**Pending hardware validation.** The [offline loader check](BOARD-LOADERS.md) verified the three original configuration files and the [packed receiver](PACKED.md) with two parser versions. No hardware run is recorded here. The first test uses generated weights and inputs, so it needs no model download.

## Before connecting

Use a ULX3S v3.0.x only after confirming the FPGA marking **LFE5U-85F-6BG381C**, the [pin assignments](https://github.com/emard/ulx3s/blob/6a92cec6b177191c5b0f80e260013a1f8ec147dd/doc/constraints/ulx3s_v20.lpf) and the [board manual](https://github.com/emard/ulx3s/blob/6a92cec6b177191c5b0f80e260013a1f8ec147dd/doc/MANUAL.md). All four images use the on-board oscillator and the FT231XS USB serial interface. Other ECP5 boards may have completely different connections.

Connect the board using its US1 programming and serial connector. Use one matching board on the host. A volatile load immediately replaces the current running FPGA design and its state. Only proceed on a board that can be interrupted. The commands below target SRAM. They omit the flash-writing option. The test scripts do not program the FPGA or discover devices automatically. The serial client sends an identification request to the exact device path supplied, so confirm that path before use.

## Prepare the client

Start at the repository root or the local test package root. Use Python 3.11+ and a working [openFPGALoader installation with ULX3S support](https://trabucayre.github.io/openFPGALoader/compatibility/board.html). Keep the workspace private. For a build from source, see [Build and simulation](BOARD-BUILD.md). Set `IMAGES` to the absolute path of the generated files if they are elsewhere. The local package puts them in `board-build/`.

```bash
set -euo pipefail
CODE="$PWD/reproduce/arm-atlas/code"
IMAGES="${IMAGES:-$PWD/board-build}"
WORK=$(mktemp -d)
python3 -m venv "$WORK/serial-tools"
PY="$WORK/serial-tools/bin/python"
"$PY" -m pip install --only-binary=:all: pyserial==3.5
"$PY" -B "$CODE/board_summary.py" --images "$IMAGES"
command -v openFPGALoader
printf 'Hardware observations will go into %s\n' "$WORK"
```

To test the optional packed design, also verify its configuration file before programming.

```bash
"$PY" -B "$CODE/board_summary.py" --packed --images "$IMAGES"
```

The digest check uses the recorded seed-1 images. If you rebuild with different tool versions, inspect any differences and establish the provenance of the new files before use. Do not mix images from different builds in a comparison.

## Measure one image at a time

Set `PORT` in the same shell to the actual local serial device for the confirmed board. Close other programs using that port. Start with `receiver`. The [board manual](https://github.com/emard/ulx3s/blob/6a92cec6b177191c5b0f80e260013a1f8ec147dd/doc/MANUAL.md) documents this volatile upload command. Verify that the expected serial port is available after programming before starting the client.

```bash
: "${PORT:?Set PORT to the confirmed ULX3S serial device}"
IMAGE=receiver
openFPGALoader -b ulx3s "$IMAGES/$IMAGE-1.bit"
```

```bash
"$PY" -B "$CODE/board_test.py" --port "$PORT" --path "$IMAGE" --rounds 8 >"$WORK/$IMAGE.csv"
```

To compare all three, repeat those two steps with `IMAGE=original` and `IMAGE=reuse`. Recheck the device path after every volatile load. Each run verifies the image identifier before sending any parameter data. It uploads parameters once, then tests eight rounds of three patterns for a total of 24 passes. Every pass checks the exact cycle count of each matrix and compares all 896 restored integers with an independent Python calculation.

```bash
"$PY" -B "$CODE/board_summary.py" --serial \
    "$WORK/original.csv" "$WORK/reuse.csv" "$WORK/receiver.csv"
```

To isolate the effect of packing, repeat the same programming and measurement steps with `IMAGE=packed` after measuring `receiver`. Compare the pair as follows. To compare all four against the original, append the packed file to the three-file command above.

```bash
"$PY" -B "$CODE/board_summary.py" --serial "$WORK/receiver.csv" "$WORK/packed.csv"
```

The report accepts the receiver pair, the original three or all four synthetic serial run files. It checks their paths, trial order, output hashes, byte counts and core counters, and excludes the first round of three passes. It reports setup time separately, then the median, nearest-rank 95th percentile and ratio of medians. These physical files contain no hostnames, port paths, weights or prompts. Retain the board revision and USB host configuration separately. The CSV transport label is supplied by the program and does not attest to the identity of a device.

The hardware timer starts when the first input pair enters an engine and ends when its last output pair is ready. The host timer includes packing, Python calls, USB transfers, unpacking and restoration. It excludes the external configuration tool, port open, generation of the test cases, reference comparisons and writing the CSV. Use a fresh output directory for a new study. If the device goes away or a checksum fails, stop and check the connection. A failed or partial parameter upload requires a complete new upload. No request is retried silently.

## Optional trained model

From the private [feedback workspace](FEEDBACK-REPRODUCE.md), use its NumPy environment with pySerial installed. Use the same image and port after confirming the board is authorized to receive the private parameters. Keep the capture on the host. The live client generates the activation vectors as it goes. It opens the previously checked trace only after the two sequences finish.

```bash
python3 -B kit/code/board_live.py --port "$PORT" --path "$IMAGE" >"raw/board-live-$IMAGE.csv"
```

## Wire format

* The link uses 1,000,000 baud, eight data bits, no parity, one stop bit and no flow control. Each command waits for a complete reply. A request starts with ASCII `T3`, a reply with `R3`. Both have a one-byte opcode or status, one-byte tag, unsigned 16-bit little-endian payload length and payload. The last two bytes are the big-endian CRC-16/XMODEM of the bytes following the magic, initialized to zero. This check detects transmission errors.
* Command 1 returns eight bytes. The fields are protocol version 1, path ID (0 original, 1 reuse, 2 receiver, 3 packed), output width, clock in MHz, baud rate in Mbaud, reserved zero, armed flag and next map index.
* Command 2 loads 2,048 little-endian 20-byte weight entries. The low 146 bits are used. The original and reuse paths append 896 unsigned little-endian 16-bit gains. The receiver and packed paths retain those gains on the host. An accepted load resets the computation and disarms it until the complete parameter packet passes its checksum.
* Commands 16 through 23 select the next matrix in order. The request supplies signed input bytes. Only the original path repeats each vector for every 16-row output tile. The response starts with a little-endian 16-bit clock count. Fixed-width results then occupy 46 or 30 bits per lane, least significant bits first, grouped four at a time into 23 or 15 bytes. No intermediate row padding is required.
* Path 3 uses the same counter. If the remaining length equals 30 bits per row, decode as the fixed receiver. If shorter, first read one 5-bit signed-width descriptor (1 through 30) per 16 rows, least significant bits first, with zero padding to the next byte. Each group follows in order with 16 two's-complement values at the given width. Width *w* consumes *2w* bytes. The entire payload must be consumed. A larger payload is invalid.
* Status 0 indicates success. Values 1 through 5 mean checksum failure, invalid opcode or size, parameters missing, wrong map index, and internal execution timeout. Missing stop bits or a gap of about 336 ms during reception abandon the incomplete frame. A lost reply can leave the host and FPGA at different map indices. Start a fresh upload.

[Design and results](BOARD.md) · [Client](code/board_host.py) · [Independent test inputs](code/board_data.py) · [Attribution](NOTICE.md)
