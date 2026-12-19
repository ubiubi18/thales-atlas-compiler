# Attribution and scope

Original experiment code is covered by the [project MITNC-1.0 license](../../LICENSE). This is an independent research exercise. Hardware names identify the systems measured. There is no manufacturer endorsement or warranty.

## Runtime and model

The ARM code builds on the project's [Qwen3 compact conversion and kernels](../qwen-pi/compact/README.md) and the ggml authors' [llama.cpp b13467](https://github.com/ggml-org/llama.cpp/tree/ef5421c58de4dc8a16d43b920701f5e83589621c). The code uses their IQ4_XS layout and signed lookup values. [MIT notice for llama.cpp](../qwen-pi/licenses/llama.cpp-MIT.txt). New changes include AArch64 accumulation and prefetch alternatives, measured selection, an optional setter in private CPU builds for both hosts, the offline completion worker and the evaluation harnesses. The installed library is unchanged. The build scripts edit only pinned source in the scratch directory.

The earlier experimental GGUF is a calibrated and requantized derivative of the Qwen team's Qwen3-0.6B-Base via Arm's release. Refer to the [model lineage, exact pins and changes](../qwen-pi/licenses/NOTICE.md) and [Apache License 2.0](../qwen-pi/licenses/Qwen-Apache-2.0.txt). The numerical equality checks here compare execution paths on the same quantized model. They do not assert equivalence to original BF16 or to another quantization.

The published OpenAI and Etched work motivated the questions about measured ceilings and feedback-driven tuning. This study uses separate code, hardware, models and baselines. There is no Etched measurement here.

The repository contains source and measurements. It excludes third-party runtimes, text corpora, activation captures, trained parameters and GGUF files. The external tools, model files and datasets retain their respective terms.

## Byte model experiments

The small language models were trained from scratch for this experiment on [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1), by Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher, drawn from Wikipedia contributors. [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843). The [pinned metadata](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) lists [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and [GFDL](https://www.gnu.org/licenses/fdl-1.3.html). The [dataset card](https://huggingface.co/datasets/Salesforce/wikitext) also refers to [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) in its licensing section. We flag the discrepancy for anyone considering redistribution. The local transformation joins the raw rows with newline separators, converts text to bytes and samples windows. The analysis publishes aggregate metrics and fingerprints only. Do not assume that the repository MITNC-1.0 grant covers the corpus, trained weights or third-party tools. PyTorch, NumPy and Apache Arrow are installed separately for reproduction.

## Hardware tools

The RTL, numeric reference and experiments are original project code. They use separately installed [Amaranth](https://github.com/amaranth-lang/amaranth), [Yosys](https://github.com/YosysHQ/yosys), [nextpnr](https://github.com/YosysHQ/nextpnr) and [YoWASP](https://yowasp.org/). Their individual terms apply to those tools. The archive includes timing and utilization reports from the open-source toolchain. The source repository excludes tool binaries, FPGA databases and generated bitstreams. Lattice and ECP5 identify the selected timing model. No FPGA manufacturer, chip designer or model provider has validated these estimates.

## ULX3S interface

The clock and USB serial assignments follow [EMARD’s ULX3S constraints](https://github.com/emard/ulx3s/blob/6a92cec6b177191c5b0f80e260013a1f8ec147dd/doc/constraints/ulx3s_v20.lpf) and [board manual](https://github.com/emard/ulx3s/blob/6a92cec6b177191c5b0f80e260013a1f8ec147dd/doc/MANUAL.md). Copyright (c) 2016–2018 EMARD. The [original license notice](licenses/ULX3S.md) is included. This project uses three renamed ports and its own top level. It does not redistribute the PCB design.

The simulation uses the separately installed [Yosys CXXRTL runtime](https://github.com/YosysHQ/yosys) and the serial client uses [pySerial](https://github.com/pyserial/pyserial). Those tools retain their own licenses. The local checkout package may include up to four generated FPGA configuration files. They contain this circuit with empty parameter memory, have been checked in software only, and are specific to the stated device and pin assignments. No affiliation, endorsement or physical validation by EMARD, Radiona, Lattice or FTDI is implied.

The [offline reader](BOARD-LOADERS.md) links against separately obtained openFPGALoader parser sources under the Apache License 2.0. See the upstream notices for [v1.2.0](https://github.com/trabucayre/openFPGALoader/blob/v1.2.0/LICENSE) and [v0.12.0](https://github.com/trabucayre/openFPGALoader/blob/v0.12.0/LICENSE) and the [Ubuntu source package](https://packages.ubuntu.com/noble/openfpgaloader). The original test driver is covered by this project’s MITNC-1.0 license. The upstream implementation, built executables and parsed configuration bytes are excluded from this repository.
