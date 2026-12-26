# Earlier 0.6 development comparison

These results were collected **before the final runtime changes**. They explain the seven Wasm cases, the camera experiment and the work on shared observation costs. Use the [release report](BENCHMARKS.md) for results on the frozen sources. All measurements here use Adaptive.

We ran 0.5.0 at `32a1f7a` (A) and an earlier 0.6 development build (B) in A1, B1, B2, A2 order on the same M2 Max with macOS 27.4, Rust 1.100.0 and Node 26.15.1. Both used four suite workers. Concurrent host load varied substantially. We kept the **first complete candidate run** for the [Arena JSON](../bench/baselines/v0.6.0-study-benchmark.json) and [Grand JSON](../bench/baselines/v0.6.0-study-grand-standard.json). See the [historical 0.5.0 measurements](BENCHMARKS_0_5.md) for the earlier environment. A1 and A2 are fresh controls.

## Arena

The [860 external](../bench/datasets.lock.json) and [514 synthetic](../bench/synthetic-514.lock.json) images contain 1,746 positive instances. Arena uses expected payloads or spatial annotations. A deadline is a search request. The standard score includes late returns. Offline is a bounded search. The four profiles in B1 had zero misdecodes, duplicate or extra emissions and false positives on 374 negative images, including 353 strict negatives.

| Engine | Setting | Matches | Recall | Throughput p50 / p95 (ms) |
| --- | --- | ---: | ---: | ---: |
| Native | 42 ms | 1,064 | 60.94% | 20.87 / 42.98 |
| Native | Offline | 1,533 | 87.80% | 24.02 / 723.18 |
| Wasm SIMD128 | 42 ms | 798 | 45.70% | 34.58 / 53.94 |
| Wasm SIMD128 | Offline | 1,505 | 86.20% | 49.02 / 1288.93 |

The comparison below joins 1,374 image IDs and uses the 0.5.0 grader for both versions. On time counts matched instances on calls that returned by 42 ms. Late counts **calls**, including misses. Time columns are in milliseconds per image. These percentiles use the ordered individual measurements. The public JSON interpolates throughput quantiles.

| Engine | Run | 42 ms matches | On time | Late | Mean | p50 | p95 | Offline matches | Offline mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | A1 | 1,129 | 1,129 | 29 | 20.27 | 13.64 | 39.15 | 1,558 | 232.04 |
| Native | B1 | 1,064 | 1,038 | 81 | 22.22 | 20.87 | 43.00 | 1,533 | 265.04 |
| Native | B2 | 1,152 | 1,128 | 8 | 20.35 | 15.78 | 39.17 | 1,556 | 240.83 |
| Native | A2 | 1,013 | 1,011 | 80 | 23.47 | 21.82 | 43.10 | 1,549 | 260.47 |
| Wasm SIMD128 | A1 | 977 | 977 | 43 | 22.00 | 20.81 | 40.05 | 1,555 | 247.62 |
| Wasm SIMD128 | B1 | 798 | 784 | 186 | 26.75 | 34.58 | 54.01 | 1,505 | 294.81 |
| Wasm SIMD128 | B2 | 948 | 948 | 36 | 22.65 | 23.66 | 39.80 | 1,537 | 259.06 |
| Wasm SIMD128 | A2 | 922 | 921 | 104 | 25.14 | 30.11 | 47.41 | 1,491 | 277.55 |

A1 to B1 gained 20 and lost 85 Native matches, and gained 12 and lost 191 Wasm matches at 42 ms. One image can account for many symbols. On seven dense BoofCV images alone, Native lost 52 net matches while the offline counts agreed. B2 used the same binaries as B1. The differences between B1 and B2 make a single sequential run a poor estimate of the version effect.

## Same-image comparison

Each pair uses the same decoded RGBA buffer, orientation and symbol count. The first reader alternates by image. Pairs p1 and p2 use one lane with opposite starting orders and only the 42 ms profiles. Pairs paired4 and paired4b use four lanes and include Offline. Pairs q4a and q4b use the same four-lane driver with only the 42 ms profiles. All pairs below are A / B except gains / losses, which are changes in matched counts per image for B. The order and concurrency differ from the standard suite.

| Pair | Engine | Search | Matches | Gains / losses | On time | Mean ms | p95 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| p1 | Native | 42ms | 1,226 / 1,232 | 15 / 9 | 1,226 / 1,232 | 19.66 / 19.79 | 39.10 / 39.18 |
| p1 | Wasm SIMD128 | 42ms | 986 / 986 | 7 / 7 | 986 / 986 | 21.29 / 21.11 | 39.20 / 39.16 |
| p2 | Native | 42ms | 1,231 / 1,229 | 9 / 11 | 1,231 / 1,229 | 19.45 / 19.32 | 39.07 / 39.06 |
| p2 | Wasm SIMD128 | 42ms | 993 / 992 | 5 / 6 | 991 / 990 | 20.97 / 20.93 | 39.09 / 39.10 |
| paired4 | Native | 42ms | 995 / 998 | 22 / 19 | 993 / 991 | 21.61 / 21.45 | 39.36 / 39.39 |
| paired4 | Native | offline | 1,537 / 1,532 | 7 / 12 | — | 255.25 / 255.27 | 754.08 / 737.33 |
| paired4 | Wasm SIMD128 | 42ms | 900 / 865 | 40 / 75 | 893 / 860 | 25.98 / 26.56 | 49.94 / 48.77 |
| paired4 | Wasm SIMD128 | offline | 1,447 / 1,409 | 19 / 57 | — | 278.09 / 277.11 | 796.30 / 850.49 |
| paired4b | Native | 42ms | 1,058 / 1,068 | 46 / 36 | 1,058 / 1,068 | 21.86 / 21.97 | 39.78 / 39.92 |
| paired4b | Native | offline | 1,528 / 1,530 | 6 / 4 | — | 275.66 / 275.36 | 824.23 / 812.29 |
| paired4b | Wasm SIMD128 | 42ms | 833 / 805 | 60 / 88 | 816 / 794 | 29.06 / 30.25 | 68.69 / 72.53 |
| paired4b | Wasm SIMD128 | offline | 1,501 / 1,510 | 16 / 7 | — | 305.03 / 303.71 | 1156.46 / 1020.53 |
| q4a | Native | 42ms | 1,093 / 1,102 | 36 / 27 | 1,088 / 1,099 | 21.88 / 21.84 | 40.85 / 40.46 |
| q4a | Wasm SIMD128 | 42ms | 907 / 908 | 51 / 50 | 893 / 891 | 24.53 / 24.92 | 45.71 / 45.40 |
| q4b | Native | 42ms | 986 / 1,033 | 65 / 18 | 980 / 1,025 | 22.21 / 21.94 | 40.61 / 40.54 |
| q4b | Wasm SIMD128 | 42ms | 894 / 899 | 59 / 54 | 883 / 891 | 25.29 / 25.60 | 44.91 / 47.76 |

Across p1 and p2, Native returned 2,457 / 2,461 matches by 42 ms and averaged 19.55 / 19.56 ms. Wasm returned 1,977 / 1,976 on time and averaged 21.13 / 21.02 ms. Each version had 3,492 opportunities across two passes over the same images. In a paired bootstrap of image IDs (2,000 resamples with both repeats together), the central 95% intervals for B minus A were −0.40 to +0.74 percentage points on Native and −0.32 to +0.30 on Wasm. These intervals are conditional on those runs. They do not establish equivalence or account for variation between machines and workloads.

The two four-lane runs with Offline enabled gave different results. Native returned 2,051 / 2,059 matches on time, while Wasm fell from 1,709 to 1,654. The Wasm change was −1.58 percentage points with a conditional 95% interval of −3.06 to −0.21. Wasm mean time rose from 27.52 to 28.41 ms and the pooled p95 from 60.30 to 63.36 ms. Each version made 2,748 calls, of which 387 / 400 ran late. The same seven images lost matches in both directions of execution order. None of those seven lost a match on either single-lane 42 ms pass. The [Wasm worker](../bench/adapters/wasm-worker.mjs) runs Offline before the 42 ms call on the same worker and image in the full suite. The workload and runtime state differ from the 42 ms only tests.

Across these four-lane repeats, Offline matched 3,065 / 3,062 Native and 2,948 / 2,919 Wasm targets. The per-image comparisons found no image with a loss in both four-lane Offline runs. The lower total and the concurrent 42 ms signal motivated the follow-up comparison.

In a further test we kept four lanes, removed both per-image Offline calls and alternated the first reader in two opposite orders. Wasm returned 1,776 / 1,782 on-time matches from 3,492 repeated opportunities. Average time was 24.91 / 25.26 ms. The runs were sequential and host load changed. This comparison cannot assign a causal effect to the preceding Offline call alone.

On the seven images that lost matches twice in the four-lane full suite, two single-lane rechecks with Offline retained each gave both readers 8 matches out of 12 targets. One recheck gained and lost a match on different images. On the common clock, both builds scored 10 with the first work-price table and 9 with the second. Their outputs and ordered ledger events agreed within each table. Clock replay removes the differences in elapsed time that affect a live reader.

A separate four-worker diagnostic used all six orderings of three conditions on the same seven selected images. Across 72 repeated opportunities per version and condition, the 42 ms searches matched 54 / 53 with no preceding Offline call, 57 / 55 after Offline on the same engine and 59 / 59 after Offline on a separate engine. These counts include late matches. Worker CPU time and host time diverged. This small panel does not establish engine state as the cause of the full-suite regression.

## Grand standard

The B1 run matched **7,389** of **10,611** graded instances in **20,689** evaluated frames. Timings cover the 10,689 corpus frames including 78 exploratory items. The other 10,000 frames are a separate adversarial negative test. Each run recorded zero wrong payloads on graded positives and zero positives on this negative set.

| Run | Matches | Recall | Mean ms | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 7,436 | 70.08% | 141.59 | 5.72 | 650.06 |
| B1 | 7,389 | 69.64% | 138.15 | 7.28 | 652.04 |
| B2 | 7,443 | 70.14% | 133.43 | 6.26 | 650.05 |
| A2 | 7,414 | 69.87% | 138.21 | 6.57 | 650.11 |

## Deadline diagnostics

The [observation reader](OBSERVATION_DESIGN.md) can charge the same recorded work to both builds. Diagnostics use separately instrumented binaries. A missing price requires another measurement before scoring a replay. We combined extra projection and ring markers with the next common boundary so the same work is charged once.

* A Native case lost its successful branch when the choice window crossed 17,000 µs and a second admission changed at 9,900 µs. The candidate protects the displaced unscaled view on a capped, disputed graph. In a 1 ms sweep from 16 through 60 ms, the reference succeeded at 17–25 and 42 ms. The candidate succeeded at 17–60 ms. The observed adjacent losses disappeared in the 21-case development panel.
* A Wasm case lost its successful repair when 6,000 µs admitted another view. With three price tables and three values around that boundary, correct outcomes increased from 3/9 to 9/9. These are repeated tests of one target.
* For 53 Native and 147 Wasm images selected for changed A1/B1 scores, replaying the same action costs gave equal scores across versions under each of two price tables. Parallel Native verification events could occur in a different order. Equal scores under a common clock do not bound completion time on a busy host.

The standard suites repeatedly lost two Native and seven Wasm images offline. These are a separate selection from the seven concurrent 42 ms cases. Under matched action prices, Native scored 2 / 2 on one table and 1 / 1 on the other. Wasm scored 6 / 6 on each table. A shared cost model reproduces agreement on those paths. Actual CPU time and scheduler delays remain outside that model.

## Saved Gray8 and live camera

The SM-S938N used a separate test package, the same rear 1× camera and the Adaptive release AAR for each version. Direct Gray8 replay used a 7-byte offset and 16 bytes of row padding. Input hashes and installed APKs were checked. Each main replay included 3,470 scored positive calls and 194 negatives at 42 ms, including repeated targets and tracking. There were no late calls, wrong reads or false positives in these four 42 ms runs.

| Run | Exact by 42 ms | Mean / p95 ms across 3,664 calls | General live presentations | Moving-test presentations |
| --- | ---: | ---: | ---: | ---: |
| A1 | 3,074 | 14.51 / 39.17 | 30 / 43 | 6 / 9 |
| B1 | 3,093 | 13.58 / 39.16 | 32 / 43 | 5 / 9 |
| B2 | 3,078 | 14.73 / 39.17 | 34 / 43 | 4 / 9 |
| A2 | 2,995 | 17.00 / 39.31 | 32 / 43 | 7 / 9 |

For the two live tests we exclude 250 ms at either end of each display and require an exact payload by 42 ms. The high-speed L7 subset fell from 3/6 to 0/6 presentations. Across all live calls including transitions, 0/3,156 (A) and 1/3,163 (B) exceeded 42 ms. The late call returned no symbol in 45.566 ms. The measured interval includes the SDK boundary. It is separate from first-read latency across multiple exposures.

Four additional counterbalanced replay pairs each used 979 positives and 64 negatives at 42 ms. A recorded 3,253 and B recorded 3,352 on-time matches in 3,916 positive attempts each. Across 4,172 calls per version, 8 (A) and 0 (B) were late. These repeats share inputs. The 16 and 60 ms checks also had late returns.

An additional lab app recorded both versions' input frames through a bounded writer. Each of the two resulting clips was replayed twice per SDK in A–B–B–A order. Frame checksums were verified before replay. The table pools dependent repeats of **one** symbol. A presentation counts once on its first correct return by 42 ms. The recording workload differs from the live test above.

| Replay | Motion | Exact frames A / B | Acquired presentations A / B |
| --- | --- | ---: | ---: |
| Independent | fast | 83 / 87 of 678 | 45 / 46 of 48 |
| Independent | slow | 98 / 101 of 168 | 12 / 12 of 12 |
| Independent | still | 161 / 162 of 168 | 12 / 12 of 12 |
| Tracking | fast | 109 / 124 of 678 | 45 / 46 of 48 |
| Tracking | slow | 130 / 144 of 168 | 12 / 12 of 12 |
| Tracking | still | 168 / 168 of 168 | 12 / 12 of 12 |

A second live comparison increased the number of fast movements and reversed the release order to B, A, A, B. Each pass showed the same L7 symbol 12 times at high speed, three times slowly and three times at rest. Raw recording was off. A acquired 10/36 and B acquired 17/36 overall. The fast subset rose from 4/24 to 7/24, the opposite direction from the first live test. Late returns occurred on 2/1,716 and 1/1,721 calls respectively. The second late B call spent 41.730 ms in the engine and returned at 42.169 ms. Neither test supports a reliable gain on fast motion.

A separate replay kept the intervening frames and approximated the recorded SDK entry times on the two raw clips. The two releases returned 68 and 58 correct high-speed frames out of 339. With the same order and no pacing, both returned 72. On the clip recorded with B, B read 5/169 high-speed frames live and 38/169 on paced replay. Two replays agreed on 32 frames missed live. Of those, 20 followed a read that had already succeeded on replay and could continue a previous lattice. The other 12 started at the same coarse scan, whose median duration fell from 11.22 ms live to 3.40 ms on replay. A later first acquisition can change the next frame's work. This comparison cannot separate camera load, CPU scheduling and prior state.

## Scope and remaining checks

This mobile subset used a 960-pixel limit for 92 images. We recovered the full-size originals and the separate field photos for the [subsequent study](BENCHMARKS.md#saved-inputs). Extreme curvature still requires independent coordinate checks even when a payload passes. The clock experiments cover selected paths. They establish neither a universal deadline nor monotonic recovery for arbitrary workloads. See the [roadmap](ROADMAP.md) for the remaining checks.
