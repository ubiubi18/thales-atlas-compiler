# Attribution and scope

The [repository MITNC-1.0 license](../../../LICENSE) covers original contributions by
ubiubi18. External components retain their own licenses. This is independent
research. No endorsement is implied.

- [TinyLlamas](https://huggingface.co/karpathy/tinyllamas), by Andrej Karpathy,
  provides the MIT-labelled TinyStories checkpoints. Local TAC files are
  converted research artifacts. [llama2.c](https://github.com/karpathy/llama2.c)
  describes the legacy data layout. Its [MIT notice](../../stories15m/LICENSE.llama2.c) is included.
- The local TAC model files embed the externally sourced vocabulary from
  [llama2.c](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin).
  The upstream [tokenizer export](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.py)
  identifies Meta's tokenizer. See the [attribution](Notice),
  [Llama 2 Community License](https://github.com/meta-llama/llama/blob/llama_v2/LICENSE) and
  [Acceptable Use Policy](https://github.com/meta-llama/llama/blob/llama_v2/USE_POLICY.md). The project license does
  not extend to Meta materials. Retain all applicable notices and check the terms before redistribution.
- The [GGUF conversions](https://huggingface.co/shibatch/stories-converted/tree/4724c9612ac3278f58aa2dbd4d79457e2672247d)
  are labelled MIT by shibatch. The comparison runtime is
  [llama.cpp b13467](https://github.com/ggml-org/llama.cpp/releases/tag/b13467),
  with its [MIT notice](LICENSE.llama.cpp). Apple Accelerate and
  [zlib](https://zlib.net/zlib_license.html) are external system dependencies.
- Ronen Eldan and Yuanzhi Li, [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
  [paper](https://arxiv.org/abs/2305.07759). The dataset card specifies
  [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). See sections 1.11 and
  3.5 for computational results. The source archive includes statistics,
  row indices and hashes. The story texts and token sequences are excluded.
- For the vocabulary experiments, the model cards of [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct),
  [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and
  [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) identify Apache-2.0.
  Only numeric summaries and provenance are supplied. The external embeddings are excluded.

This directory excludes model files, tokenizer data,
executables and corpus samples. Optional reproduction obtains
dependencies and model data from their original hosts.

The local build creates converted weights with an embedded tokenizer.
Check the applicable upstream terms before sharing any generated files.
No license to third-party model weights, tokenizers or datasets is granted
by the repository license. The code and measurements are provided without
warranty. Performance and accuracy are specific to the stated setup.
