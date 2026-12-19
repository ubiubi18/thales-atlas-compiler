# Reading the ULX3S 85F images on two ARM hosts

**Both openFPGALoader parsers returned the same configuration bytes for all four images.** Each reported ECP5 device ID `0x41113043` (LFE5U-85). The test ran offline. It made no USB or JTAG connection and measured no hardware performance.

[Interface simulation](BOARD.md) · [Hardware procedure](BOARD-TEST.md) · [License notices](NOTICE.md#ulx3s-interface)

## What matched

| Seed-1 image | File bytes | Parsed bytes | SHA-256 of parsed bytes on both hosts |
|---|---:|---:|---|
| Original | 404,880 | 404,852 | `ec7fd3ee146852a72b8783ee01a436744aebdcbc64fbcdad43754f7cd851a161` |
| Reuse inputs | 406,457 | 406,429 | `52c9b6e3dce9c46d3ae6c790dc5e618ad919fd2819ff4c8e8ee5edb4b93b9f52` |
| Reuse inputs and scale on CPU | 392,685 | 392,657 | `243d111de86872b9cbc14fe8da4532cf814ffa6809e44e1b0e5bbd1973bfffb2` |
| Packed receiver | 396,750 | 396,722 | `aa89c4c4ba16ba84c9481fff327ec2676f6e9160e2fe7768a6825b561c9d4231` |

For each of these files the parser returned every byte after the first 28 bytes. The check compared that suffix directly and hashed the returned buffer separately. The header length is an observation about these four builds. Full-file digests are recorded in the [original](results/m1/board-routes.csv) and [packed](results/m1/packed-routes.csv) routing manifests.

| Host | Parser source | Serial client available for later use | Records |
|---|---|---|---|
| Apple M1 Max | [openFPGALoader 1.2.0](https://github.com/trabucayre/openFPGALoader/tree/v1.2.0) | Python 3.13.15, pySerial 3.5 | [Mac CSV](results/m1/board-loader.csv) |
| Raspberry Pi 4 | [Ubuntu Noble 0.12.0-1](https://packages.ubuntu.com/noble/openfpgaloader) | Python 3.12.3, pySerial 3.5 | [Pi CSV](results/pi4/board-loader.csv) |

The separate packed image records are available for the [Mac](results/m1/packed-loader.csv) and [Pi](results/pi4/packed-loader.csv).

The first Mac check linked parser objects from a local loader build. The Pi check compiled the same three source units from the Ubuntu source package. Both hosts then ran the standalone probe below. The installed or locally built loader utilities listed the `ulx3s` board with the `ft231X` bridge. The parser sees the device ID in the file. Only a physical check can establish which board is connected.

## Verify the archived results

At the repository root, run the following commands with Python 3.11 or newer. They check all eight rows, match the input sizes and hashes to the build manifests and compare the two sets of payload records. They require neither images nor a loader installation.

```bash
python3 -B reproduce/arm-atlas/code/board_loader.py
python3 -B reproduce/arm-atlas/code/board_loader.py --packed
```

## Repeat the file check

Use the three original seed-1 images or reproduce them using the [build instructions](BOARD-BUILD.md). The check rejects a different input digest before invoking the parser. Keep generated files in a private scratch directory.

In Bash, start at the repository root with `IMAGES` set to the absolute path of the directory containing the three `.bit` files. Choose `m1` or `pi4` to select the source release. The commands require curl, a C++17 compiler and zlib development headers. The Pi source archive contains the same parser sources as the unpacked Ubuntu package.

```bash
set -euo pipefail
: "${IMAGES:?Set IMAGES to the directory of the three seed-1 files}"
CODE="$PWD/reproduce/arm-atlas/code"
WORK=$(mktemp -d)
SOURCE=m1
case "$SOURCE" in
  m1)
    URL=https://github.com/trabucayre/openFPGALoader/archive/refs/tags/v1.2.0.tar.gz
    SHA=f75e9896bd8c6310f98ecd629ed260ecaa83329c31e0f8f831b07531aa64d30a
    ;;
  pi4)
    URL=https://ports.ubuntu.com/ubuntu-ports/pool/universe/o/openfpgaloader/openfpgaloader_0.12.0.orig.tar.gz
    SHA=4c087f5c2510b8d5307b82eb85e621a699e6aa89505734fa1d5447d64473294e
    ;;
  *) exit 2 ;;
esac
curl -fsSL --proto '=https' --proto-redir '=https' "$URL" -o "$WORK/source.tar.gz"
python3 - "$WORK/source.tar.gz" "$SHA" <<'PY'
import hashlib, pathlib, sys
if hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest() != sys.argv[2]:
    raise SystemExit("Unexpected source archive digest")
PY
tar -xzf "$WORK/source.tar.gz" -C "$WORK" --strip-components=1
SRC="$WORK/src"
c++ -std=c++17 -O1 -DHAS_ZLIB=1 -I"$SRC" \
  "$CODE/board_loader.cpp" "$SRC/latticeBitParser.cpp" \
  "$SRC/configBitstreamParser.cpp" "$SRC/display.cpp" -lz -o "$WORK/probe"
python3 -B "$CODE/board_loader.py" --probe "$WORK/probe" --images "$IMAGES"
```

For the [fourth image](PACKED.md), use the same probe with `IMAGES` set to the folder containing `packed-1.bit`.

```bash
python3 -B "$CODE/board_loader.py" --packed --probe "$WORK/probe" --images "$IMAGES"
```

The [C++ probe](code/board_loader.cpp) uses the upstream Lattice file parser. The [Python driver](code/board_loader.py) creates a temporary directory per image and checks the ID, size, bytes and SHA-256. Only the summaries, hashes and original probe sources are published.

## What remains open

The provisional target is a ULX3S v3.0.x with an LFE5U-85F-6BG381C. The [v3.0.x constraints](https://github.com/emard/ulx3s/blob/6a92cec6b177191c5b0f80e260013a1f8ec147dd/doc/constraints/ulx3s_v20.lpf) and [v3.1.6 and v3.1.7 constraints](https://github.com/emard/ulx3s/blob/6a92cec6b177191c5b0f80e260013a1f8ec147dd/doc/constraints/prototype/ulx3s_v316.lpf) agree on the three signals used here. They assign the 25 MHz clock to G2, FPGA receive to M1 and FPGA transmit to L4. This comparison covers only those pins. It does not certify another board revision. Check the actual PCB, device marking, connections and running configuration before using the [physical test procedure](BOARD-TEST.md).
