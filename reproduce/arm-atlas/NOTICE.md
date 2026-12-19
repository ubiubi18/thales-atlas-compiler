# Attribution and scope

Original experiment code is covered by the [project MIT license](../../LICENSE). This is an independent research exercise. Hardware names identify the systems measured. There is no manufacturer endorsement or warranty.

## Runtime and model

The ARM code builds on the project's [Qwen3 compact conversion and kernels](../qwen-pi/compact/README.md) and the ggml authors' [llama.cpp b13467](https://github.com/ggml-org/llama.cpp/tree/ef5421c58de4dc8a16d43b920701f5e83589621c). The code uses their IQ4_XS layout and signed lookup values. [MIT notice for llama.cpp](../qwen-pi/licenses/llama.cpp-MIT.txt). New changes include AArch64 accumulation and prefetch alternatives, measured selection, an optional setter in private CPU builds for both hosts, the offline completion worker and the evaluation harnesses. The installed library is unchanged. The build scripts edit only pinned source in the scratch directory.

The earlier experimental GGUF is a calibrated and requantized derivative of the Qwen team's Qwen3-0.6B-Base via Arm's release. Refer to the [model lineage, exact pins and changes](../qwen-pi/licenses/NOTICE.md) and [Apache License 2.0](../qwen-pi/licenses/Qwen-Apache-2.0.txt). The numerical equality checks here compare execution paths on the same quantized model. They do not assert equivalence to original BF16 or to another quantization.

The published OpenAI and Etched work motivated the questions about measured ceilings and feedback-driven tuning. This study uses separate code, hardware, models and baselines. There is no Etched measurement here.

The archive contains source and measurements only. It excludes third-party runtimes, text corpora, activation captures, trained parameters and GGUF files. The external tools, model files and datasets retain their respective terms.

## Byte model experiments

The small language models were trained from scratch for this experiment on [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1), by Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher, drawn from Wikipedia contributors. [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843). The [pinned metadata](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) lists [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and [GFDL](https://www.gnu.org/licenses/fdl-1.3.html). The [dataset card](https://huggingface.co/datasets/Salesforce/wikitext) also refers to [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) in its licensing section. We flag the discrepancy for anyone considering redistribution. The local transformation joins the raw rows with newline separators, converts text to bytes and samples windows. The analysis publishes aggregate metrics and fingerprints only. Do not assume that the repository MIT grant covers the corpus, trained weights or third-party tools. PyTorch, NumPy and Apache Arrow are installed separately for reproduction.

## Hardware tools

The RTL, numeric reference and experiments are original project code. They use separately installed [Amaranth](https://github.com/amaranth-lang/amaranth), [Yosys](https://github.com/YosysHQ/yosys), [nextpnr](https://github.com/YosysHQ/nextpnr) and [YoWASP](https://yowasp.org/). Their individual terms apply to those tools. The archive includes timing and utilization reports from the open-source toolchain. It excludes tool binaries, FPGA databases, bitstreams and board-specific configurations. Lattice and ECP5 identify the selected timing model. No FPGA manufacturer, chip designer or model provider has validated these estimates.
