# Attribution and licenses

The original loader in `code/libpte_mmu.c` and both `inputs/*.pte` files
are unmodified copies from [alesha-pro/weird-silicon, 02-pte-tuning](https://github.com/alesha-pro/weird-silicon/tree/063d4e43b0018a066648b13bc0c42a55a02f220c/02-pte-tuning).
Copyright (c) 2026 alesha-pro. The [MIT notice](LICENSE.upstream) also
accompanies the transformed pair in `compressed/joint.ij`. The joint file
encodes the same two page permutations. We did no additional training.
Upstream's demo already illustrates multiple virtual views. The timed baseline
is the reset-and-remap call used by its live generation script.

Our benchmark code, documentation and results are released under the
[repository MITNC-1.0 license](../../LICENSE). Please preserve both license notices
when redistributing this package or substantial portions of its sources.

[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)
is provided by the Qwen team under [Apache License 2.0](LICENSE.Qwen).
This kit downloads selected weights separately. No Qwen weights, rank tables
or third-party runtime binaries are included. Users are responsible for
the applicable terms for those downloads and for any downstream distribution.

This independent evaluation has no implied upstream endorsement. The software
is provided without warranty. Use trusted adapter files and an isolated
single-reader process. The original loader uses fixed virtual addresses
within its reserved mapping. Do not edit weights through any view.

## Live generation extension

[The patch](live/cached-views.patch) modifies the upstream C loader and
Python demo at the revision above. The patch and the two prompts reused
in [bench_live.py](live/bench_live.py) include material by alesha-pro,
copyright 2026, covered by the [upstream MIT license](LICENSE.upstream).
The original C demo already showed multiple mappings. We added optional
cached PyTorch bindings, ownership and cleanup checks, and a benchmark.
The [repository MITNC-1.0 license](../../LICENSE) covers our original contributions.

The full-model benchmark separately downloads the [pinned Qwen3-8B
checkpoint](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)
under [Apache 2.0](LICENSE.Qwen). It changes which gate pages the model
reads in memory. It distributes no checkpoint, gate data, VM images or
runtime binaries. PyTorch, Transformers and other independently installed
dependencies retain their respective licenses. This work has no implied
endorsement from the original author, Qwen or the runtime maintainers.
