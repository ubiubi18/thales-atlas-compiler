# BD and BE · Rights, attribution and scope

The original code in these experiments uses the [repository MIT license](../../LICENSE). This is an independent benchmark. No affiliation, upstream review, sponsorship or endorsement is implied. The repository license covers this project's own contributions. Each external work retains its own terms.

## Models

The Qwen team released [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1) and [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539) under Apache License 2.0. See the [1.7B license](https://huggingface.co/Qwen/Qwen3-1.7B-Base/blob/ea980cb0a6c2ae4b936e82123acc929f1cec04c1/LICENSE) and [4B license](https://huggingface.co/Qwen/Qwen3-4B-Base/blob/906bfd4b4dc7f14ee4320094d8b41684abff8539/LICENSE). [File identities](bd/models.json) pin the revisions used here.

Local modifications include precision conversion, channel gains, rotations, affine Q4 coding, correction of body and tied vocabulary codes, a packed index and separately trained hidden-state predictors. This directory publishes code, hashes and numerical measurements only. We do not redistribute checkpoints, tokenizer files, trained drafts, lists of token IDs or extracted tensors. Check the original terms, keep applicable notices and document changes when distributing derivatives.

## Data

[WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) by Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher derives from work by Wikipedia contributors. See [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843). The [pinned metadata](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) lists [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and [GFDL](https://www.gnu.org/licenses/fdl-1.3.html). The [dataset card](https://huggingface.co/datasets/Salesforce/wikitext) also refers to [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Consult the source before redistributing any of the underlying material. Locally we join rows, tokenize and sample windows. No corpus passages, prompts, features or generated sequences are included.

## Software and related methods

Z Lab's [ParoQuant loader and kernels](https://github.com/z-lab/paroquant/tree/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1) are external, copyright 2025 Z Lab, [MIT](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/LICENSE). MLX, MLX-LM, Apple SDKs, NumPy, Apache Arrow and other dependencies are obtained separately and retain their own licenses. See the earlier [AX](../av-az/ax/NOTICE.md), [BB](../ba-bc/bb/NOTICE.md) and [BC](../ba-bc/bc/NOTICE.md) implementation credits. BD and BE use the two larger checkpoints above in place of the earlier 0.6B checkpoint.

Related methods include [QuantEase](https://arxiv.org/abs/2309.01885), [GPTQ](https://arxiv.org/abs/2210.17323), [speculative decoding](https://arxiv.org/abs/2211.17192), [EAGLE](https://arxiv.org/abs/2401.15077) and [EAGLE-3](https://arxiv.org/abs/2503.01840). These are methodological references. We use our own bounded greedy decoder, rounding implementation and fitted predictors. The measurements do not establish priority, general-purpose speedups or a comparison with those projects' optimized runtimes.
