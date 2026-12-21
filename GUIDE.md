# What can a language model reuse?

We wanted to run open AI models on smaller computers. Follow a poem from one
shared sum to a word, then see which ideas helped on real models. Each section
has an animation, an explanation and a way to check the result.

[Qwen3 model (private)](#01-thales-and-ai) · [The poem](#02-finish-the-poem) · [Five surprises](#13-six-spheres) · [Five useful findings](#18-foot-or-tail) · [Full catalog](README.md#more-findings)

## 01 Thales and AI

> [!NOTE]
> **Qwen3-0.6B-Base-Thales-Q4** is currently private on Hugging Face pending further testing.
> The [benchmark results and runner source](reproduce/qwen3-thales/) remain public.

**Can geometry help an AI fit on a smaller computer?** We turned pairs of
weights like arrows, let rounding errors cancel and shared numbers across words.
Our Qwen3-0.6B-Base file went from **335.45 MB to 293.97 MB** compared with
plain four-bit weights. It got **521 more next-token guesses right** on 32,768
WikiText-2 targets. Across four short conversations on an M1 Max CPU, the
first timing series gained 8.2% and the 12-pair repeat gained **5.7%**.

The downloaded release measured **+4.8%** in another 12 pairs.
On a second set of 16,384 targets, the smaller model got 256 more right.
The English test measures how often the next piece of text matched.
The faster run used direct arithmetic. The smaller model is lossy. The
original higher-precision model still scored higher, and the M1 Max GPU ran slower with the new weights. This combined
test does not isolate a speed advantage from Thales’ circle.

[Hugging Face model (private)](https://huggingface.co/Ubiubi18/Qwen3-0.6B-Base-Thales-Q4) · [Benchmark and controls](reproduce/qwen3-thales/) · [Why the shortcut can cost time](#12-qwen3)

<img src="assets/guide/01-thales-circle.gif" width="540" alt="We cut 41 MB from Qwen3 compared with our plain Q4 conversion. A separate arrow example shows why combining two inputs once can give three scores.">

[Next · Finish the poem](#02-finish-the-poem)

## 02 Finish the poem

> The moon is up, the stars are bright.<br>
> I close my eyes and say good ____.

Which ending would you choose? The next nine steps follow a deliberately tiny
model. It can score three rhymes with a single shared sum. Then it reads the
last two words to choose a winner. The model in the opening is a separate,
much larger experiment.

[Watch the whole poem](assets/guide/02-poem.gif) · [Try it with the supplied training data](reproduce/poem/)

<img src="assets/guide/02-poem.gif" width="540" alt="A model trained on twelve poems scores three rhymes together. The words say good lift night from 20 points to 45.">

[Next · Six words](#03-six-words)

## 03 Six words

The model can complete a line with **sight, night, light, way, day** or **play**. It counts
clues in the first line. The words *moon* and *stars* point to night. The
ending of *bright* tells it which rhyme to try. The other three words use
different inputs, so they get a separate calculation.

[All 12 training couplets](reproduce/poem/poems.tsv) · [How the model counts](reproduce/poem/model.py)

<img src="assets/guide/03-six-words.gif" width="540" alt="Six possible words split into two families. Sight, night and light rhyme with bright.">

[Next · Learning the weights](#04-learning-the-weights)

## 04 Learning the weights

We picked a simple rule. Each night-sky word is worth 3 and each matching
rhyme is worth 4. In these examples, each poem supplies one of each. The model
learns the counts. We deliberately chose examples that produce matching directions.

| Last word | Times seen | Pair of weights |
|---|---:|---|
| sight | 1 | (3, 4) |
| night | 2 | (6, 8) |
| light | 3 | (9, 12) |

[See the weights, phrase counts and scores](reproduce/poem/trained.json)

<img src="assets/guide/04-learning-weights.gif" width="540" alt="Counting the training lines gives three pairs of weights, (3, 4), (6, 8) and (9, 12).">

[Next · The right angle](#05-the-right-angle)

## 05 The right angle

Walk three steps right, then four up. Join the start to the finish with an
arrow. Draw a circle with that arrow as its diameter. The bend lies on the rim.
Thales’ theorem says that joining the two ends of a diameter to a third point
on the rim always makes a right angle there.

Now Pythagoras gives the length. Three squared plus four squared is
9 + 16 = 25. The arrow is **five steps long**.

[Another right triangle in the actual atlas](README.md#the-thales-circle)

<img src="assets/guide/05-right-angle.gif" width="540" alt="A three-step walk to the right and four steps up forms a right triangle. Its five-step arrow is a circle diameter.">

[Next · One direction](#06-one-direction)

## 06 One direction

Divide each arrow by its length.

| Word | Arrow | Length | One step |
|---|---|---:|---|
| sight | (3, 4) | 5 | (0.6, 0.8) |
| night | (6, 8) | 10 | (0.6, 0.8) |
| light | (9, 12) | 15 | (0.6, 0.8) |

All three point the same way. Before the poem arrives, save the shortest arrow
and the multipliers **1, 2 and 3**. The circle makes this easy to picture.
The computer can recognize proportional numbers without drawing it.

[How the routes are stored](reproduce/poem/trained.json)

<img src="assets/guide/06-one-direction.gif" width="540" alt="Three arrows differ in length and share a direction of 0.6 right and 0.8 up.">

[Next · Two clues](#07-two-clues)

## 07 Two clues

Now the first line arrives. *Moon* and *stars* give two sky clues. *Bright*
gives one rhyme clue. Both inputs matter to every word in this group.

**2 × 3 + 1 × 4 = 10**

That is the score for one copy of the shortest arrow. If the clues change,
the model needs a fresh sum. It can keep the arrow and its multipliers.

[Follow the inference calculation](reproduce/poem/model.py)

<img src="assets/guide/07-two-clues.gif" width="540" alt="Moon and stars count twice and bright once. Two times three plus four equals ten.">

[Next · Three scores](#08-three-scores)

## 08 Three scores

| Word | Direct score | Reused score |
|---|---|---|
| sight | 2 × 3 + 1 × 4 = 10 | 10 × 1 = **10** |
| night | 2 × 6 + 1 × 8 = 20 | 10 × 2 = **20** |
| light | 2 × 9 + 1 × 12 = 30 | 10 × 3 = **30** |

Why does it work? Doubling both weights doubles the whole sum for the same
inputs. Tripling them triples it. **Light** is winning so far.

[Compare both calculations](reproduce/poem/model.py)

<img src="assets/guide/08-three-scores.gif" width="540" alt="One shared score of ten becomes ten, twenty and thirty for sight, night and light.">

[Next · Good night](#09-good-night)

## 09 Good night

> I close my eyes and say good ____.

The training poems contain *say good night*. The model remembers which word
followed each familiar pair. We chose a 25-point bonus for a match.

The score for **night** rises from 20 to **45**. It beats light at 30.
That last clue changes the winner without repeating the first calculation.

[Check the learned phrases](reproduce/poem/trained.json)

<img src="assets/guide/09-good-night.gif" width="540" alt="The phrase say good adds 25 points to night. Its new score of 45 wins.">

[Next · New endings](#10-new-endings)

## 10 New endings

Keep the first line and change just the second. The three first-line scores
stay at 10, 20 and 30.

| New line | Winning score | Ending |
|---|---|---|
| I close my eyes and say good … | 20 + 25 | night |
| I reach across and dim the … | 30 + 25 | light |
| A little owl flies out of … | 10 + 25 | sight |

The model compares several candidates at once. It still chooses one word
per ending. [Run all three examples](reproduce/poem/)

<img src="assets/guide/10-new-endings.gif" width="540" alt="Three different second lines select night, light and sight from the same first-line calculation.">

[Next · The stopwatch](#11-the-stopwatch)

## 11 The stopwatch

On one M1 Max CPU core, the median cost of scoring six words and picking one
fell from **3.33 to 3.15 nanoseconds** in a long loop. Across 32 paired runs,
the geometric mean was 5.9% more choices per second. Parsing the poem and
training are outside that timing. Both paths agreed in all 1,701 checks.

[Scorer](reproduce/poem/timing.cpp) · [Every timing pair](reproduce/poem/timing.csv) · [How to repeat the test](reproduce/poem/)

<img src="assets/guide/11-poem-speed.gif" width="540" alt="Direct scoring took 3.33 ns per choice and reuse took 3.15 ns. All 1,701 checks matched.">

[Next · Qwen3](#12-qwen3)

## 12 Qwen3

**Looking up a score can cost more than doing the math.** We tried both
ways on our compact Qwen3 checkpoint. Direct arithmetic gave us **16.31
tokens/s**. Reusing directions gave **2.32 tokens/s** on the same weights.
Each new input needs new scores. Writing and reading the tables took longer
than the arithmetic they replaced.

We found repeating directions in three public MLX Qwen3 files, too.
Across 1,024 rows we saw about **126 raw code directions** per sampled
input pair. Even random four-bit pairs had only 143. Each group still needs
its own scale and offset. All three ran faster with direct math. On the public Base file, our direct CPU runner
delivered **3.20× the throughput** of MLX-LM with FP32 arithmetic on
the CPU (15.64 versus 4.89 tokens/s). All 96 output IDs matched.
MLX-LM on the M1 Max GPU was much faster at 390.73 tokens/s.

The smaller file in section 01 uses rotations, joint rounding and vocabulary
sharing. Both timed variants use direct math, four streams and matching
prefixes. The 5.7% gain comes from comparing those two files with the same
runner. On the M1 Max GPU the smaller model ran 3.3% slower.

[Try it on the public weights](reproduce/qwen3-thales/DIRECTIONS.md) · [Earlier six-table test on the oscillator variant](reproduce/qwen3-thales/results/arrow-summary.csv) · [Model and evidence](reproduce/qwen3-thales/)

<img src="assets/guide/12-qwen3-lookup.gif" width="540" alt="Three public Qwen3 files contain repeated directions. Batching helps and lookup slows the CPU. With the public Base file our CPU runner beats MLX-LM on the CPU, while MLX-LM on the GPU is faster than both.">

[Next · Six spheres](#13-six-spheres)

## 13 Six spheres

**Surprise 1 · We fit a tiny model into 25,885 bytes.** Draw a circle around
a right triangle, then spin the circle into a sphere. The eight corners of a box
centered inside the sphere sit at the same distance from its center. We used
32 boxes across six spheres. The 256 corners give a byte 256 possible meanings.
For example, `01001011` selects the weights (24, −48, −48).

The model learned to use these choices from the start. We restored all
**110,203 bytes** of its integer representation. The compact runner produced
1.73× as many characters per second as the expanded version with the same cache.
A simple Cartesian grid ran just as fast and predicted better. An arbitrary
model would have to be changed to fit these choices.

[Sphere construction, source and checks](reproduce/thales-spheres/) · [Memory tradeoffs](reproduce/thales-spheres/ram/)

<img src="assets/findings/six-spheres.gif" width="540" alt="Thales’ circle becomes a sphere. One shared sum gives 28, 56 and 84. A byte selects three weights on a sphere. The archive restores all 110,203 bytes of the integer model.">

[Next · Faster switches](#14-faster-switches)

## 14 Faster switches

**Surprise 2 · A 102× faster switch barely changed the wait.** Imagine three
jobs that each need a different set of tools. We got the tools ready ahead of
time so Qwen3-8B could switch quickly. Three adapter switches took **0.98 ms**
instead of 99.43 ms on an ARM64 Linux VM. All 24 requests matched their
reference tokens and scores. Generating the answers took almost the entire
117 seconds. A faster switch matters most when switching is a large part of
the work.

[Live adapter experiment and timings](reproduce/pte-switch/live/)

<img src="assets/findings/adapter-switching.gif" width="540" alt="Preparing three adapter views in advance cuts switching to under one millisecond. Both complete cycles still take about 117 seconds.">

[Next · Four bits](#15-four-bits)

## 15 Four bits

**Surprise 3 · Four-bit weights averaged 3.723 bits.** Suppose a long list
contains the same few patterns over and over. Give the common ones short
names and the rare ones longer names. On 18 DeepSeek expert matrices, we
reduced average storage from **4.250 to 3.723 bits per weight**, counting
scales as well. We restored all 212,336,640 codes and 6,635,520 scales.
A further 40 slices averaged 3.732 bits. This measures file storage.

[Packet format, tests and decoding](reproduce/#fp4-block-packets)

<img src="assets/findings/four-bit-storage.gif" width="540" alt="Short codes for common patterns reduce average storage to 3.723 bits per weight including scales. Every weight and scale is restored.">

[Next · When errors cancel](#16-when-errors-cancel)

## 16 When errors cancel

**Surprise 4 · Bigger rounding errors can give a better total.** The sum
2.4 + 3.4 equals 5.8. Round both down and you get 5. Round the second up
and you get 6. The second number is farther from the original, but the
total is closer.

When we rounded Qwen3’s vocabulary table with this idea in mind, squared
weight error went **up 26%** and squared output error went **down 83%**.
The extra vocabulary change raised the number of correct predictions from
6,158 to 6,226 on 16,384 targets.

[How errors cancel](reproduce/ba-bc/bb/#follow-up--the-shared-vocabulary) · [Prediction counts](reproduce/ba-bc/bb/results/confirm-quality.csv)

<img src="assets/findings/error-cancellation.gif" width="540" alt="Rounding 2.4 and 3.4 to 2 and 4 gives a closer sum. In a Qwen3 table, squared score error fell by 83% even though squared weight error rose.">

[Next · Two storytellers](#17-two-storytellers)

## 17 Two storytellers

**Surprise 5 · Two models can finish one story sooner.** A small model
suggests the next few pieces of text. A larger model checks several at
once. We let the small model reuse its reading table and added an **8 KiB**
index in place of a separate 1.20 MB table.

On 16 TinyStories prompts, the Raspberry Pi 4 produced **10.78 tokens/s**
compared with 5.99 for the larger model alone. All 512 tokens matched.
Keeping the separate table gave 10.90 tokens/s. Drafting supplied the speed
gain and sharing the table saved space.

[Drafting experiment](reproduce/av-az/ay/#second-panel--reuse-the-input-table-directly) · [Pi 4 timings](reproduce/av-az/ay/results/pi4-views.csv)

<img src="assets/findings/story-draft.gif" width="540" alt="A small model suggests the next pieces of a fox story. The larger one checks them together. An 8 KiB index lets the draft reuse its own table.">

[Next · Foot or tail](#18-foot-or-tail)

## 18 Foot or tail

**Useful 1 · Improve predictions at the same file size.**

> Mia has a pet cat. The cat has four legs and one ____.

The first Qwen3 conversion guessed **foot**. After better rounding it guessed
**tail**. We chose the example to show the change. It is separate from the
reading test. Improving both the internal weights and the vocabulary raised
the reading score from 6,091 to 6,226 correct next tokens out of 16,384.
Both files were **337,236,640 bytes**. This compares two larger conversions
than the compact checkpoint in section 01.

[Mia’s scores](reproduce/poem/mia.json) · [Three model sizes](reproduce/bd-be/bd/) · [Exact counts](reproduce/ba-bc/bb/results/confirm-quality.csv)

<img src="assets/findings/better-rounding.gif" width="540" alt="A counting game shows why rounding weights together can give a better total. In the Qwen3 example, the top guess changes from foot to tail. Both four-bit files use 337,236,640 bytes.">

[Next · Short chats](#19-short-chats)

## 19 Short chats

**Useful 2 · Give a short request a small notebook.** A language model
stores information about the text it has already read. It can start with
room for 256 tokens and grow if the request gets longer. For eight short
prompts, starting at 256 instead of 4,096 reduced peak worker memory from
**848 to 427 MiB** on the Pi 4 and from **957 to 536 MiB** on the M1 Max.
All eight answers matched. Long prompts can still need the bigger buffer.

[Memory tests and matched controls](reproduce/arm-atlas/AU.md#short-requests-and-memory)

<img src="assets/findings/short-requests.gif" width="540" alt="The AI starts with space for 256 tokens and grows when needed. Eight short prompts used 427 MiB of peak worker memory on the Pi 4, down from 848 MiB. All answers matched.">

[Next · Four requests](#20-four-requests)

## 20 Four requests

**Useful 3 · Unpack weights once for four requests.** Four friends want
pancakes. Mix one batch of batter and give each friend a separate plate.
A model can read and unpack a row of weights once, then use it with four
different inputs. Each user keeps a separate result.

On the Pi 4, four requests together produced **68.8% more tokens/s** than
stock llama.cpp on the same Qwen3-0.6B file. That figure includes faster
CPU code. Total throughput and the waiting time for one person are different
questions.

[Which work was shared](reproduce/arm-atlas/AU.md#how-reuse-works) · [Matched timings](reproduce/arm-atlas/AU.md#full-model-with-a-fixed-4096-position-context)

<img src="assets/findings/batching.gif" width="540" alt="Four requests reuse a row of weights while keeping separate scores. Together with faster CPU code, this raised total decoding throughput by 68.8% on the Pi 4.">

[Next · Shared weights](#21-shared-weights)

## 21 Shared weights

**Useful 4 · Train a small model to share.** If the same weight multiplies
two inputs, add the inputs first and multiply just once. We trained a tiny
character model around this rule and packed the tables it needed.
The M1 Max used **37.0% less cached model memory** and generated text
**7.8% faster**. Accuracy moved from 49.118% to 49.112%, yet 21.7% of the
individual top choices changed.

When every prediction had to stay the same, packing the existing tables
saved 22.9% of model memory and reduced throughput by 3.3%.

[Training, memory and exact alternatives](reproduce/thales-spheres/ram/)

<img src="assets/findings/weight-sharing.gif" width="540" alt="Adding two inputs before using a shared weight saves a multiplication. Training for reuse and packing tables cut model memory by 37% while changing about one in five top guesses.">

[Next · One library](#22-one-library)

## 22 One library

**Useful 5 · Remember the start of the story.** Three people ask about the
same library. Each question starts with the same words. Saving the work for
that opening let the Pi 4 skip **40 of 70 input tokens**. Total time fell
from **7.55 to 5.08 seconds**. On the M1 Max it fell from 559 to 399 ms.
For unrelated openings the runner skipped no work. Applications must keep
each user's conversation state isolated.

[Prefix reuse experiment](reproduce/arm-atlas/AU2.md#consecutive-prompts) · [All findings](README.md#more-findings)

<img src="assets/findings/prefix-reuse.gif" width="540" alt="Three prompts about a library start the same way. Using the saved opening avoids processing 40 of 70 input tokens again. The Pi 4 session fell from 7.55 to 5.08 seconds.">

[Back to the beginning](#01-thales-and-ai)
