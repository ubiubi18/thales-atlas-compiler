# Build and simulate the ULX3S images

Use a fresh scratch directory per host. The scripts do not program devices. The first test uses generated signed inputs and weights and requires no dataset or trained model. The [board test guide](BOARD-TEST.md) covers a separate physical measurement.

The default build creates the original three designs. For the optional fourth design, follow the [packed receiver build and simulation](RESONANCE-REPRODUCE.md#host-timing-and-pin-simulation) in the same workspace.

## Pin simulators and images

The recorded build ran on the M1 Max with Python 3.13 and Apple clang 17. Start at the repository root or the extracted archive root. The C++ test adapter requires a little-endian host and a C++17 compiler. The CLI uses Python 3.11 or newer. The pinned toolchain emits all intermediate files into `board-build/` inside the working directory. Intermediate C++, logs and FPGA configuration files stay outside Git.

```bash
set -euo pipefail
ROOT="$PWD"
WORK=$(mktemp -d)
cd "$WORK"
ln -s "$ROOT/reproduce/arm-atlas" kit
mkdir -p raw
python3 -m venv rtl-tools
rtl-tools/bin/python -m pip install --only-binary=:all: \
    amaranth==0.5.8 yowasp-yosys==0.72.0.0.post1310 \
    yowasp-nextpnr-ecp5==0.11.1.0.post826 yowasp-runtime==1.96 wasmtime==47.0.1 \
    pyserial==3.5
export PATH="$PWD/rtl-tools/bin:$PATH"
python -B kit/code/board_build.py sim
python -B kit/code/board_test.py --fault-checks >raw/board-synthetic.csv
python -B kit/code/board_pty.py >raw/board-pty.info
python -B kit/code/board_build.py route
python -B kit/code/board_summary.py --images board-build
printf 'Private build directory %s\n' "$WORK"
```

The simulator and the route command independently convert the [same top level](code/board_engine.py) to RTLIL. The simulator uses Yosys CXXRTL with assertions enabled. Its [C++ harness](code/board_sim.cpp) drives a serial request bit by bit and samples the returned TX line. The hardware build uses Yosys `synth_ecp5` with I/O cells, nextpnr with the LPF constraints and the 85K speed-grade-6 CABGA381 device, then Project Trellis tools to pack and verify the seed-1 files. The flow rejects failed clocks, missing pin placements and failed round trips. The final checksum comparison is against this study's particular recorded build.

## Repeating the pin tests on the Pi 4

The Pi run used the same generated C++ on a separate CPU with GCC 13.3 and Python 3.12.3. You can repeat the simulator build on that host. To use precisely the same generated sources without another toolchain installation, copy the three `board-build/*.cc` files and the matching YoWASP CXXRTL runtime headers privately. Preserve the runtime's license notices. The runtime directory is named `share/include/backends/cxxrtl/runtime` under the installed `yowasp_yosys` package. Put it at `runtime/` in the Pi workspace. Supply the same `kit` sources and install pySerial 3.5 in the local Python environment for the pseudo-terminal test.

```bash
set -euo pipefail
mkdir -p raw
nice -n 10 python3 -B kit/code/board_build.py compile --runtime runtime
nice -n 10 python3 -B kit/code/board_test.py --fault-checks >raw/board-synthetic.csv
nice -n 10 python3 -B kit/code/board_pty.py >raw/board-pty.info
```

## Optional trained model and feedback

Use the private [AN, AM](REPRODUCE.md#an) and [feedback reconstruction](FEEDBACK-REPRODUCE.md) steps to create the seed-101 parameters, AM captures and previously verified Amaranth traces. In that private workspace, use the same simulator build and a Python environment containing NumPy. The recorded versions were 2.3.5 on the Mac and 1.26.4 on the Pi. On the shared Pi the runs used nice level 10 and one OpenBLAS thread.

```bash
python3 -B kit/code/board_test.py --vectors private/rtlvec/bank_thales17.json >raw/board-captured.csv
python3 -B kit/code/board_live.py >raw/board-live.csv
```

The first command compares three recorded matrix inputs with the independent reference and serial output. The second runs the host-side model directly from each serial result and checks all saved tensors against the previous trace. No test corpus, parameter files, input captures or generated continuations are required for the archived audit.

## Offline audit

The following check uses the Python standard library. Run it at the repository root or extracted archive root. It regenerates the summary in a temporary copy. It checks the three image digests in their recorded table for the expected format. To compare actual configuration bytes use the separate `--images` command above.

```bash
set -euo pipefail
AUDIT=$(mktemp -d)
cp -R reproduce/arm-atlas "$AUDIT/arm-atlas"
python3 -B "$AUDIT/arm-atlas/code/board_summary.py"
diff -u reproduce/arm-atlas/results/board-summary.csv "$AUDIT/arm-atlas/results/board-summary.csv"
```

The summary compares the two hosts' `board-synthetic.csv`, `board-captured.csv` and `board-live.csv` files, checks the model hashes against `feedback-check.csv`, and verifies nine nextpnr records in `board-routes.csv` against `board-reports.json`. To audit a fresh run, put these files and the two `board-pty.info` records in a separate copy of the results tree under the respective host directories.

[Results and limitations](BOARD.md) · [Hardware procedure](BOARD-TEST.md) · [Third-party notices](NOTICE.md)
