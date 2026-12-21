# Inputs and credits

Original contributions are covered by the [repository license](../../LICENSE).
This study uses [Tiny Shakespeare in Andrej Karpathy’s char-rnn repository](https://github.com/karpathy/char-rnn/blob/370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt).
The 1,115,394-byte source file is read unchanged. Each split builds a
character vocabulary and separate training and test windows. The
[reproduction guide](REPRODUCE.md) pins the input revision and digest.

NumPy, PyTorch and Apple development tools are external dependencies.
The repository includes original experiment code, aggregate measurements,
per-trial timings, geometry and digests. The raw corpus, original and
trained model files, prompt and generated token sequences, and compiled
executables are excluded.

The files under `recorded/` preserve the measurements from the M1 Max
run. [portable-paths.json](recorded/portable-paths.json) identifies the
original and distributed digests for the two measured sources whose
default input paths changed to a relative data directory. The training
and measurement helper modules retain only functions needed for this
study. The offline table experiments use a local digest function so that
no separate checkpoint collection is required.

The [grid follow-up](grids/README.md) also uses
[Shakespeare’s Sonnets, Project Gutenberg ebook 1041](https://www.gutenberg.org/ebooks/1041),
prepared by the Project Gutenberg Shakespeare Team. This text is used
only for frozen-model evaluation. The repository excludes its text.
The [method](grids/METHOD.md) describes the normalization and overlap check.

The follow-up preserves the original measurements. For the extended
decoders and the cache regression check, [decoder-changes.json](grids/decoder-changes.json) pairs the
original digests with those of the new code. The follow-up has its own
[source digests](grids/sources.json).

The [memory study](ram/README.md) uses the same two texts and the same
exclusions. Its [source digests](ram/recorded/sources.json) distinguish
the files used for measurement from the distributed versions with
repository-relative paths, a one-model example and offline verification.
The [measurement metadata](ram/recorded/validation.json) retains the
original source revision and digests for the generated native code.
