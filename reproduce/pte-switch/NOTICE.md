# Attribution and licenses

The original loader in `code/libpte_mmu.c` and both `inputs/*.pte` files
are unmodified copies from [alesha-pro/weird-silicon, 02-pte-tuning](https://github.com/alesha-pro/weird-silicon/tree/063d4e43b0018a066648b13bc0c42a55a02f220c/02-pte-tuning).
Copyright (c) 2026 alesha-pro. The [MIT notice](LICENSE.upstream) also
accompanies the transformed pair in `compressed/joint.ij`. The joint file
encodes the same two page permutations. We did no additional training.
Upstream's demo already illustrates multiple virtual views. The timed baseline
is the reset-and-remap call used by its live generation script.

Our benchmark code, documentation and results are released under the
[repository MIT license](../../LICENSE). Please preserve both MIT notices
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
