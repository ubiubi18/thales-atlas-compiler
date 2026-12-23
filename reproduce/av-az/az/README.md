# AZ · Storage and load time for TAB1 packets

**Indexed TAB1 saved 5.15% on disk and restored all 18 packets byte for byte.** Ordinary PTWM loaded faster on both hosts. In the [follow-up on 15 matrices](#a-smaller-lookup-table-for-the-pi), the best wrapped reader took 38.36 vs 13.32 ms per matrix on the Mac and 237.50 vs 103.16 ms on the Pi.

The reported **6.59× and 3.13×** gains compare the tuned reader with our original wrapper. They assume an existing 68-byte restart index per matrix. For fast local loads, PTWM and Zstandard both beat the indexed reader.

[Reproduction](REPRODUCE.md) · [Data and software notices](NOTICE.md) · [Packet manifest](results/packets.csv) · [Load times](results/summary.csv) · [Pairwise comparisons](results/paired.csv)

## Complete warm load, milliseconds per matrix

Each cell is the median of 90 file loads. The output is a pair of byte strings containing all original MXFP4 weights and their matching scales. The sizes are the sum of the 18 files, plus any required index files.

| Method | Bytes | M1 Max | Pi 4 |
|---|---:|---:|---:|
| Raw weight and scale bytes | 112,803,840 | 0.93 | 20.25 |
| Zstandard level 3 | 104,840,517 | 6.53 | 49.74 |
| PTWM 1.1.0, two tensors | 104,242,713 | 13.28 | 100.36 |
| PTWM + TAB1, original decoder | 98,869,402 | 254.02 | 739.41 |
| Same with hardware CRC | 98,869,402 | 179.45 | 603.07 |
| Same with lookup and NEON, one stream | 98,869,402 | 145.04 | 623.04 |
| Indexed, two threads, one stream each | 98,870,626 | 77.31 | **344.33** |
| Indexed, one thread, four interleaved streams | 98,870,626 | 69.96 | 620.14 |
| Indexed, two threads, four streams each | 98,870,626 | **38.44** | 357.26 |
| Standalone TAB1, same index and four streams per thread | 98,822,278 | 35.94 | 308.99 |

The Mac benefited from overlapping four independent streams inside a thread. Compared with the simpler split across two threads this doubled throughput and won 90/90 comparisons. On the Pi it won 40/90 with a paired speed ratio of 0.970×. A more complicated schedule can lose even when it works well on another ARM processor.

## What changed in the decoder

- **Checksums.** [The original reader](../../blocks.cpp) computes two CRCs one bit at a time. The hardware control replaces those loops with ARM CRC32 instructions, retaining the original entropy decoder, temporary symbol array and packing. The paired speed factors were 1.42× on the Mac and 1.22× on the Pi.
- **Lookup and NEON.** [The new reader](decode.cpp) builds direct magnitude lookup tables from the original frequency data (up to 655,360 bytes) and precomputes the conditional count thresholds for 32 values. Each entropy stream still has one scalar rANS state. NEON checks the palette and packs the low and high nibbles of 32 decoded symbols at once. The result goes directly into the destination. The unindexed implementation changes several things at once. Its effect cannot be assigned solely to NEON.
- **Optional index.** Split the blocks into eight successive ranges. Each of the seven internal boundaries needs an unsigned 32-bit reverse cursor and an unsigned 32-bit rANS state. An `AZI2` marker, the original packet checksum and the index checksum bring the total to 68 bytes, or **1,224 bytes for all 18 matrices**. The loader checks the ending state and cursor of each range against the next boundary as well as both original CRCs. Two workers can each handle four ranges, either in sequence or interleaved. The original packets need no edits.
- **One-time work.** Creating the index separately took a median **143.94 ms** per matrix on the Mac and **550.65 ms** on the Pi. This includes reading a standalone TAB1 packet, decoding, checking it and writing the small index file. The index hashes agreed on both machines. Keep the index for repeat loads. The measured rates assume that it already exists.

## A smaller lookup table for the Pi

The Pi’s result prompted a second test with the same packet format. A magnitude lookup now stores one candidate per 32 consecutive rANS slots plus eight exact entries for any boundary crossings. Testing the exact cumulative frequency recovers the original symbol even when several narrow bins occupy one group. For mode 2 this reduces the **magnitude lookup alone from 655,360 to 20,800 bytes**. The second change refills the entropy state one byte at a time only when necessary.

A pilot used native calls on three matrices (00, 03 and 06). For the follow-up we timed complete loads in a fresh eight-way comparison. The table shows medians across the **other 15 matrices**, four trials per matrix. This separates the pilot inputs. The earlier baseline study already used all 18 matrices.

| Wrapped file load | M1 Max ms | Pi 4 ms |
|---|---:|---:|
| Ordinary paired PTWM | 13.32 | 103.16 |
| Original wrapper | 254.06 | 748.96 |
| Original lookup, one stream per worker | 78.08 | 351.83 |
| Original lookup, four streams per worker | 38.79 | 368.10 |
| Compact lookup, one per worker | 70.63 | 278.17 |
| Compact lookup, four per worker | **38.36** | 283.99 |
| Conditional refill only, one per worker | 61.15 | 312.24 |
| Compact lookup and conditional refill, one per worker | 53.27 | **237.50** |

On the Pi, combining both changes beat the earlier two-thread split in 60/60 trials, a paired **1.49×** improvement. On the Mac the compact four-stream variant was effectively tied with the full table (1.003×, 42 wins out of 60). The host-specific choices reached **3.13×** and **6.59×**, respectively, against the original wrapper. Both still lost 60/60 comparisons against ordinary PTWM. Including the three pilot matrices changes these paired ratios versus the wrapper to 3.12× on the Pi and 6.60× on the Mac. All 576 additional timed outputs per device matched. The speed ratios apply to this research loader.

[Follow-up and exclusions](results/followup.csv) · [Mac loads](results/m1-followup-loads.csv) · [Pi loads](results/pi4-followup-loads.csv) · [Mac index digests](results/m1-followup-indices.csv) · [Pi index digests](results/pi4-followup-indices.csv)

## When would the storage saving pay for itself?

Each indexed, wrapped record was smaller than its ordinary PTWM counterpart. The savings ranged from 4.56% to 5.55%, totaling **5,372,087 bytes**. Using the first comparison’s mean times for one load of each of the 18 matrices, the original four-stream implementation added 0.461 s on the Mac and 4.627 s on the Pi relative to PTWM. Dividing saved bytes by extra seconds gives **11.65 MB/s on the Mac** and **1.16 MB/s on the Pi**. Only below these approximate transfer rates does the saved transfer time cover the added load time in a serial transfer-then-load model. This calculation assumes a prebuilt index, unchanged transfer rate, no overlap, no per-file latency and no filesystem block padding. This is a calculation. We did not measure network transfer or cold-storage performance.

## Evidence and limits

[The 18 full matrices](../../blocks.json) come from six experts, three matrices per expert, with **212,336,640 MXFP4 codes and 6,635,520 scales**. The 112,803,840 raw bytes preserve the distinction between positive and negative zero. They span a sample of one DeepSeek checkpoint. The comparison excludes any tensors outside the sample. Standalone TAB1, raw and Zstandard rely on external tensor identity and shape information. Both PTWM cases carry that information. In the adapter a 16-byte header precedes the TAB1 bytes. PTWM adds 48,060 more bytes of framing across the sample. The counts measure logical file length.

The [timer](bench.py) starts before the local file read and includes index reads, native calls, checksum checks where supplied, table creation, thread setup, allocation, Python copies and returning both byte strings. Warm-up loads and the SHA-256 manifest checks precede the timed trials. Every timed result is compared in full with the original after the timer stops. The five timed rounds per matrix balance order across all 18 matrices. Each method occupies every position nine times. Speed ratios are geometric means of paired elapsed-time ratios. The 90 trials per method repeatedly load the same set of matrices.

Both hosts matched every byte in all **1,476 timed loads per host**, including the follow-up. [The synthetic checks](check.cpp) passed 143 positive cases and rejected 272 malformed or unsupported cases for each of the four builds on each host. The Pi reported `get_throttled=0x0` before and after the benchmark. The hardware checks and the timings do not establish peak RAM, cold boot time, GPU readiness or tokens per second. These findings apply to these bindings and packet choices.

[M1 Max loads](results/m1-loads.csv) · [Pi 4 loads](results/pi4-loads.csv) · [M1 Max indices](results/m1-indices.csv) · [Pi 4 indices](results/pi4-indices.csv)
