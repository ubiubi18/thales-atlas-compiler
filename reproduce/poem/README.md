# One sum, three rhymes

> The moon is up, the stars are bright.<br>
> I close my eyes and say good ____.

**Why “night”?** The clues give “sight” 10 points. The other two words use twice and three times the same weights, so one sum gives “night” 20 and “light” 30. The phrase “say good” adds 25 to “night”. It wins with 45. We designed the rows to share this work. Linearity makes the arithmetic possible. The circle helps draw it.

[Follow the illustrated example](../../GUIDE.md#02-finish-the-poem) · [Watch the GIF](../../assets/guide/02-poem.gif)

- [All twelve training couplets](poems.tsv), [model code](model.py), [learned counts, weights and examples](trained.json)
- [Scoring benchmark](timing.cpp), [all timings](timing.csv) and [Qwen3 comparison](qwen3.csv)

## How the small model works

This is a count-based language model that chooses an ending from six words. Its input features, the strengths 3 and 4, the six candidates, and the 25-point phrase bonus are hand-designed. The training pass reads the 12 original couplets, counts which clues occur with each ending and learns a dictionary of two-word phrases. Each family of poems has one sky clue and one rhyme cue per example. This deliberately gives proportional weights. The test couplets are new combinations of the clues and phrases. The model is a teaching example and its ability to finish these lines says little about unfamiliar poetry.

The first line gives four numbers. Two count night-sky words and a rhyme spelled “ight” or “ite.” The other two count day-sky words and an “ay” rhyme. Only the first two contribute to sight, night and light. The other pair is used for way, day and play. Even though the directions match, the two input pairs require separate calculations. A score of zero gets one count before probabilities are normalized. This smoothing leaves the top word unchanged.

For the first group the shortest arrow is (3, 4), length 5. Dividing by 5 gives the direction (0.6, 0.8). Inputs (2, 1) give a score of 2 for one unit of length. Multiplying by lengths 5, 10 and 15 gives 10, 20 and 30. The integer implementation cancels the division by 5 against those lengths in advance. It computes the shortest arrow’s score of 10 and uses multipliers 1, 2 and 3. That is exactly the same math. The common work comes from proportional weights at the same input. The circle illustrates the right triangle. It is unnecessary at runtime.

Separate Qwen3 studies tested rotations, shared vocabulary rows, joint rounding, batching and cache reuse. The separate Qwen3 direction-table experiment was slower than optimized arithmetic on each of six sampled matrices. The poem speedup applies only to the six-way scorer. In [qwen3.csv](qwen3.csv), “free” is the decoded top token with surrounding whitespace stripped, and “candidate” is the best of six tokens beginning with a space. The rank and probability refer to the target token beginning with a space. Both “night” and “ night” exist in Qwen3’s vocabulary.

## Reproduce the tiny model

Use Python 3.10 or later and a C++17 compiler. The model uses only the Python standard library. Run these commands from this folder on Apple Silicon.

```sh
python3 model.py
python3 model.py "The moon is up, the stars are bright." "I close my eyes and say good"
clang++ -O3 -std=c++17 -mcpu=apple-m1 -ffp-contract=off -Wall -Wextra -Werror timing.cpp -o timing
./timing > my-timing.csv
```

The timing compares a direct calculation that already skips zero weights against one shared integer sum per input pair. Both score six words, add the same phrase bonus, select a winner and update a checksum. The input cues are already available. Text parsing, storage, training, normalization and animation are excluded. There are two warm-up pairs and 32 measured pairs per panel. Each timed pass uses 524,288 feature vectors in a repeatable, shuffled order. The poem panel uses four examples. The varied panel uses 1,701 combinations of cues and phrase matches. The benchmark checks equality for each of those combinations before timing. A speed figure is a ratio of throughputs, using a geometric mean over paired times. Nanoseconds are average cost per choice in a long loop. Other compilers and processors can give different results.

For the larger model see [Qwen3 and the direction experiment](../qwen3-thales/DIRECTIONS.md). [Mia’s cat](mia.json) is a separate rounding example linked from [the illustrated guide](../../GUIDE.md#18-foot-or-tail).
