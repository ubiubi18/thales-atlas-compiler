# Third-party notices for the stories15M benchmark

The [repository MITNC-1.0 license](../../LICENSE) covers original contributions
by ubiubi18. Upstream assets retain their own terms. The benchmark is an
independent experiment. No affiliation or endorsement is implied.

- **Checkpoint.** Andrej Karpathy's
  [TinyLlamas model card](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add)
  lists MIT for the model collection. The experiment uses
  `stories15M.bin` from that revision. We publish no original or converted
  weights. These are separately trained TinyStories weights.
- **Reference implementation.** Andrej Karpathy's
  [llama2.c](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb)
  documents the legacy checkpoint and inference format. The upstream
  [MIT copyright, permission and warranty notice](LICENSE.llama2.c)
  is included here. Files with their own notices retain those terms.
- **Tokenizer.** The experiment uses the externally hosted
  [tokenizer.bin](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin).
  The upstream [conversion source](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.py)
  identifies Meta's Llama tokenizer and carries a separate license notice.
  Review the [Llama 2 Community License](https://github.com/meta-llama/llama/blob/llama_v2/LICENSE)
  and [Acceptable Use Policy](https://github.com/meta-llama/llama/blob/llama_v2/USE_POLICY.md)
  before obtaining or using those materials. No tokenizer or upstream
  conversion script is bundled. This repository grants no license to Meta's
  materials.
- **Dataset.** Ronen Eldan and Yuanzhi Li,
  [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
  ([paper](https://arxiv.org/abs/2305.07759)). The dataset card specifies
  [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). Sections 1.11 and
  3.5 address computational results. Only aggregate benchmark results and
  verification hashes are published here. The data provider's terms apply
  separately if you redistribute the data or enhanced data.
- **Execution environment.** Apple Accelerate is an external system
  dependency. No Apple framework, SDK or compiled binary is distributed.

The optional downloader obtains inputs directly from the upstream projects.
Local outputs can include story tokens and per-position predictions. Keep
the applicable terms and attribution with any redistribution.
