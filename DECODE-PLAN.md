# DeepSeek V4.1 Flash decode plan

Local notes for `deepseek41/decode-vram`, 22 December 2026. Keep uncommitted.

## Completed

- 43a54585b grows the main GPU expert cache during decode and returns space as KV grows.
- 80ef50fb9 adds NVTX ranges to distinguish CPU work, file reads and peer waits.
- 674baac54 stages pageable promotions through two pinned buffers.
- da06e292c prefers evicting RAM copies already on GPU 0 and tracks simulated LRU.
- f573b6719 processes two short Q5_K projection rows per block.

## Evidence

The earlier eviction test generated 8,793 tokens at 26.7 tokens/s without a reported loop.
Actual RAM refills were 33,240 versus 46,225 for simulated LRU on the same routes
(28.1% fewer, zero resets). This single run cannot establish a throughput gain or quality parity.
Four targeted tests passed. Earlier traces are under `E:\Scripts\basalt\profiles\ds41-20261220-2138`.

**Retired on 22 December 2026.** Commit 90bf11853 reverted Reads v2 (988885f14 after rebase, originally b370129fe). The operator reported less stable sustained decoding and an average loss of about 3 tokens/s, bringing performance close to the baseline before the decode optimizations. This estimate comes from subsequent use. The earlier single comparisons below do not establish a repeatable gain or explain the regression. Both Reads variants are retired.

Reads v2 averaged 28.9 versus 28.5 tokens/s for the identical 2,048-token story. The 116,243-token document pair had 24,979 refills each and identical aggregate routing counters. Decode took 140.332 versus 144.863 seconds. Each comparison is one pair. The earlier isolated read timings cover the discarded batched version.

[Full results](file:///E:/Scripts/basalt/profiles/ds41-20261220-2138/DECODE-OPTIMIZATIONS-RESULTS.md)

## Next

1. Use 90bf11853 as the active decode build. Its source tree matches f573b6719, including the Q5_K optimization and the original file reader.
2. Compare IQ2_XS against itself on Windows pin discovery and the decode branch. Match worker count, RAM budget, prompt and sampling. Record sustained rates, output hashes, expert placement and refills.
3. Profile CPU joins, GPU waits and Q3_K down projections. Separate file-backed refills from physical SSD traffic. Check stability and KV growth during long generations.
