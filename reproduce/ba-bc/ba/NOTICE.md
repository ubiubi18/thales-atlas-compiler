# BA attribution

The new experiments are released under the repository’s [MIT license](../../../LICENSE). The tests use the published [AW model format](../../av-az/aw/NOTICE.md) and [AY shared Q8 rows](../../av-az/ay/NOTICE.md). Those notices apply here. In particular retain the [llama2.c MIT notice](../../stories15m/LICENSE.llama2.c) for the inference reference.

- [TinyLlamas stories15M](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add) and the [pinned tokenizer](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb) are obtained separately. See the [earlier source and tokenizer terms](../../stories15m/NOTICE.md). The experiments use an AW draft derived from that checkpoint and calibrated tables described in its notice.
- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Ronen Eldan and Yuanzhi Li supplies the training and validation examples. We tokenize selected ASCII prefixes locally. No text, query vectors, logits, tokens, learned projections or checkpoint weights are distributed here.
- The CPU kernels use ARM NEON. NumPy, Python, the platform libraries and compilers are external dependencies. Retain the applicable notices when distributing any third-party materials.

The shared reference is a compressed draft model. Agreement with its output is a diagnostic of candidate selection. These experiments establish no accuracy or speed claim for unrelated models or production deployments.
