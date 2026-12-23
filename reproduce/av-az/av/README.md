# AV · ARM review and measurement packet

**For complete prompt and reply times, use the [unmodified CPU benchmark](standard/#combined-prompt-and-generation).** The faster file changed with the machine and prompt length. The other two studies check arithmetic and isolated matrix operations. Their results cannot predict the faster full model.

| Study | Question | Result |
|---|---|---|
| [IQ4_NL candidate and counterexample](iq4/README.md) | Does the two-line change correct the proposed non-DOTPROD fallback? | Both hosts went from 9,216 to zero differences above 0.0001 on a 39,936-value ggml graph check. Rounding differences remain. |
| [Common ARM harness](compare/README.md) | Which implementation processes a small batch faster? | Thales won 96/96 comparisons against FastPath64 on two M1 Max projections and 46/48 against the proposed Pi 4 vocabulary kernel. |
| [Unmodified llama-bench](standard/README.md) | Which checkpoint wins on the full CPU workload? | At two threads on a short synthetic prompt the compact model led on the Pi and Arm led on the Mac. The long-prompt result favored the compact model on the Mac and was close on the Pi. |

The first two studies were run for AV. The unmodified benchmark records the preceding research session’s paired platform comparison with official b13467 releases. Its JSON files and reproduction scripts are included here to make it possible to review the setup without running a Thales kernel. The three experiments use different quantization formats and measure different things. No peer’s kernel was inserted in a full language model by this benchmark.

The [ARM community discussion](https://github.com/ggml-org/llama.cpp/discussions/30069) requests build, instruction-set and benchmark data. The [small-board discussion](https://github.com/ggml-org/llama.cpp/discussions/31103) includes Raspberry Pi. This is a standalone research packet for human review, with no upstream submission. Each experiment links the applicable licenses and notices.
