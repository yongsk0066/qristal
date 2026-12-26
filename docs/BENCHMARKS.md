# qristal 0.6.0 measurements

With four interleaved lanes, the frozen 0.6 reader found 203 more Native and 263 more Web targets within 42 ms than 0.5 in two passes. Seven dense images contributed more than half of both gains. On the test phone, the field app acquired a fast-moving folded code more often. The SDK acquired fewer presentations when both versions received **identical recorded frames**.

[Raw Arena report](../bench/baselines/v0.6.0-benchmark.json) · [Grand standard](../bench/baselines/v0.6.0-grand-standard.json) · [Paired counts and hashes](../bench/baselines/v0.6.0-runtime.json) · [Earlier development runs](BENCHMARKS_0_6_STUDY.md) · [Reproduction](#reproduce-the-public-runs)

## What we measured

We used 0.5.0 at `32a1f7a` and the frozen 0.6.0 sources with **Adaptive** on both sides. The packaged Web module and the default Rust and Android builds use **Analytic**. Measurements below identify local builds. Use the release checksums to verify the separately built downloads. The host was an M2 Max on macOS 27.4 with Rust 1.100.0 and Node 26.15.1. Other load on the host varied during these runs.

* Arena combines [860 external](../bench/datasets.lock.json) and [514 synthetic](../bench/synthetic-514.lock.json) images. One pass has 1,746 targets and 1,374 calls per profile. There are 374 negative images, 353 of them strict negatives. The grader uses the expected payload or the spatial annotation for the dataset.
* Raw matches include late results. For a timed score, [the grader](../bench/deadline.mjs) counts the matches in a call only if it finished by 42 ms. Late counts refer to calls, including misses. An image can lose several matches in one late call. Offline has its own finite search budget.
* Native and Wasm report engine time. Web times the same Wasm calls from an available RGBA buffer to the returned answer, including preparation, copying and result conversion. It excludes loading files, queuing the worker and displaying results. The 0.6 wrapper used both modules. It can charge synchronous staging to the new module, while the older module uses its original entry point.

## Same-image comparison

Every entry shows **0.5 → 0.6**. Each of four concurrent lanes passed the same oriented RGBA bytes and symbol limit to the two readers in succession. We alternated which reader went first by image and reversed that order on the second pass. For each module, a Wasm worker ran Offline before the timed call on the same instance. Native used different processes for the two budgets. Both sets of results went through the 0.5 grader.

Each row covers **3,492 targets and 2,748 calls per version**. Gains and losses sum the positive and negative differences in match count per image separately. We compute means and nearest-rank p95 over all calls. Neither reader emitted a wrong or extra symbol or a false positive in these passes, including late results.

| Clock | Matches | Gains / losses | Mean ms | p95 ms | Late calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native engine | 2,363 → 2,566 | 227 / 24 | 19.53 → 18.32 | 39.06 → 39.02 | 6 → 5 |
| Wasm engine | 1,995 → 2,250 | 264 / 9 | 20.94 → 18.77 | 39.09 → 38.99 | 20 → 14 |
| Web call | 1,987 → 2,250 | 272 / 9 | 21.42 → 19.23 | 39.80 → 39.07 | 45 → 16 |
| Native Offline | 3,139 → 3,153 | 18 / 4 | 223.58 → 208.17 | 651.91 → 650.55 | — |
| Wasm Offline | 3,129 → 3,146 | 22 / 5 | 241.40 → 221.07 | 653.03 → 651.31 | — |

The seven 60-symbol images accounted for 139 of the 203 additional Native matches and 161 of the 263 additional Web matches. The last column gives all positive images equal weight. The other columns count individual targets over both passes.

| Clock | Single, 1,632 | 2–8, 1,020 | 60, 840 | Mean per-image recall (%) |
| --- | ---: | ---: | ---: | ---: |
| Native engine | 1,371 → 1,410 | 696 → 721 | 296 → 435 | 80.58 → 83.18 |
| Web call | 1,310 → 1,376 | 675 → 711 | 2 → 163 | 76.88 → 81.05 |

The Web increase was 7.53 percentage points. Resampling the 1,374 image IDs with replacement 2,000 times gave a central 95% interval of +4.81 to +10.34 points. Both passes and both versions stayed together for each ID. The interval describes the observed images and runs. Related templates, repeated camera scenes and host load limit generalization.

### Seven images with earlier losses

In the [earlier four-lane study](BENCHMARKS_0_6_STUDY.md#same-image-comparison) seven images lost raw Wasm matches on both passes. These images contain **12 targets per pass** and differ from the seven dense images. In the frozen comparison Web delivered 21 → 24 on time across 24 opportunities. A correct first symbol alone would miss the second target on `detection_curved_image017.jpg`.

| Inputs | What the investigation found |
| --- | --- |
| ZXing `rotate-d` | [Periodic detection](../crates/qristal-vision/src/geometry/periodic.rs) spent time testing triples. A lower bound from the residue classes rules out work that cannot meet the finder error limit. |
| OpenCV `curved_8` | Building local lattice observations and obtaining usable addresses take separate work. A constructed graph is only an intermediate result. |
| BoofCV brightness 006 and close 021 | Conversion and scale preparation compete with the search. The staged entry point accounts for input time once. An interrupted conversion cannot supply the next image. |
| BoofCV curved 017 | A second, independent finder triple was already present. It can compete before expensive retries of the first pose. |
| BoofCV shadows 001 and `sweep-bit-glints-24B` | Repeated component and optical work was sensitive to timing. These cases do not establish a single cause for all misses. |

We also varied the preceding call on that selected panel. All six orderings of the three conditions ran once each. The totals below are **on-time Web matches out of 72** per condition. A fresh run can still miss members of the panel.

| Workers | No preceding Offline | Same engine | Separate engine |
| --- | ---: | ---: | ---: |
| 1 | 65 → 72 | 66 → 72 | 66 → 72 |
| 4 | 61 → 69 | 63 → 71 | 66 → 72 |
| 4, repeat | 33 → 48 | 42 → 43 | 35 → 55 |

The second four-worker run used the same inputs and order. Its lower counts show how much a wall-clock result can vary. The panel workers reused warmed modules. The columns describe only the call immediately preceding the measurement.

We repeated the three conditions over **all 1,374 images and 1,746 targets** with four workers, one pass per condition. Each condition used its own warmed Wasm instance. The workers rotated the order of the conditions and alternated readers on the same RGBA bytes. Timing excludes the preceding call. The preceding call changes total work and can change contention across lanes.

| Prior Offline | Web in time | Mean ms | p95 ms | Worker CPU ms | Late calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 987 → 1,171 | 21.47 → 19.14 | 39.69 → 39.06 | 20.43 → 18.32 | 20 → 5 |
| Same engine | 987 → 1,187 | 21.28 → 19.10 | 39.64 → 39.05 | 20.40 → 18.46 | 10 → 5 |
| Separate engine | 985 → 1,175 | 21.38 → 19.16 | 39.62 → 39.06 | 20.43 → 18.49 | 19 → 3 |

Across the full interleaved corpus no image lost timed Wasm matches on both passes. Three profiles had one repeated loss each, `mc-pos-012-v4Q` on timed Native, glare 033 on Native Offline and brightness 011 on Wasm Offline.

### Deadline diagnostics

The number of Web calls that met the inner deadline but returned late went from 25 to 2. For images above four megapixels those counts were 17 and 1. Mean worker CPU time fell from 19.84 to 17.80 ms. The new reader exceeded the outer deadline 16 times. One of those calls contained a correct symbol. The longest call took 69.15 ms and the largest worker CPU time among those 16 calls was 37.06 ms. These clocks separate running time from elapsed time but cannot assign the difference to a particular system service.

## Separate suites

We also ran four complete suites in order 0.5, 0.6, 0.6, 0.5 with four workers per suite. Each reader had its own run and could experience different load. We compare the first run of each version, then the second run of each. These totals use the same 3,492 targets, 2,748 calls and timing rules as the interleaved table.

| Clock | Matches | Gains / losses | Mean ms | p95 ms | Late calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native engine | 2,379 → 2,650 | 277 / 6 | 19.57 → 17.96 | 39.10 → 39.02 | 20 → 4 |
| Wasm engine | 1,977 → 2,406 | 442 / 13 | 21.40 → 18.72 | 39.85 → 38.99 | 79 → 5 |
| Web call | 1,976 → 2,406 | 443 / 13 | 21.86 → 19.10 | 41.26 → 39.06 | 99 → 6 |
| Native Offline | 3,135 → 3,161 | 28 / 2 | 226.97 → 204.18 | 656.82 → 650.06 | — |
| Wasm Offline | 3,119 → 3,149 | 35 / 5 | 246.68 → 218.04 | 664.35 → 650.13 | — |

| Clock | First comparison | Second comparison | Lower on the same image twice |
| --- | ---: | ---: | ---: |
| Native engine | 1,212 → 1,328 | 1,167 → 1,322 | 0 |
| Wasm engine | 978 → 1,204 | 999 → 1,202 | 1 |
| Web call | 978 → 1,204 | 998 → 1,202 | 1 |
| Native Offline | 1,566 → 1,579 | 1,569 → 1,582 | 0 |
| Wasm Offline | 1,556 → 1,576 | 1,563 → 1,573 | 1 |

In both separate suites, Wasm returned no symbol for `detection_curved_image042.jpg` in 0.6. Its calls finished in 36.89 and 36.95 ms, so these were misses within budget. Both 0.5 calls returned the target. In the interleaved comparison 0.6 read it once. For `detection_brightness_image011.jpg` the Offline Wasm reader returned two symbols in 0.6 and three in 0.5 in all four comparisons. The [paired data](../bench/baselines/v0.6.0-runtime.json) include the return counts and times for these checks.

### First complete 0.6 pass

The reference JSON files retain the first complete 0.6 run. Here the scores include late matches and the throughput percentiles use the report's interpolation. Counting only on-time matches gave **1,328 / 1,204 / 1,204** for Native, Wasm and the entire Web call respectively.

| Reader | Setting | Raw matches | Recall | p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Native | 42 ms | 1,328 | 76.06% | 9.55 / 39.02 |
| Native | Offline | 1,579 | 90.44% | 9.70 / 650.06 |
| Wasm SIMD128 | 42 ms | 1,204 | 68.96% | 11.64 / 38.99 |
| Wasm SIMD128 | Offline | 1,576 | 90.26% | 11.84 / 650.09 |

Axes 22–25 matched 28 / 28 / 28 out of 28 at 16 ms, 42 ms and Offline respectively. On the Grand report's Axes 26–27 the corresponding counts were 3 / 8 / 12 out of 14. These synthetic checks use different inputs and denominators from Arena.

## Grand standard

The first 0.6 pass matched **7,508 / 10,611** graded instances in **20,689** frames. Timing covers 10,689 corpus frames, including 78 exploratory items. Each run also tested 10,000 adversarial negatives. Across all four runs we observed zero false positives on them and no misdecodes, duplicate or extra emissions in the graded corpus.

| Version and pass | Matches | Recall | Mean ms | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5 first | 7,456 | 70.27% | 126.34 | 3.85 | 650.02 |
| 0.6 first | 7,508 | 70.76% | 114.17 | 3.31 | 650.01 |
| 0.6 second | 7,504 | 70.72% | 116.00 | 3.81 | 650.01 |
| 0.5 second | 7,459 | 70.29% | 126.16 | 3.66 | 650.02 |

Over both passes the paired count was 14,915 → 15,012 of 21,222. There were 104 gains and 7 losses. The candidate scored lower on the same input twice in 0 cases.

| Grand group, two passes | Targets | Matches | Gains / losses | Mean ms |
| --- | ---: | ---: | ---: | ---: |
| Broken QR | 52 | 41 → 40 | 0 / 1 | 410.75 → 413.85 |
| QSD tiers | 14,000 | 9,615 → 9,702 | 89 / 2 | 96.23 → 79.23 |
| QSD ladders | 2,670 | 2,612 → 2,618 | 8 / 2 | 18.89 → 17.85 |
| QR-DN1.0 | 4,500 | 2,647 → 2,652 | 7 / 2 | 270.19 → 270.52 |

QSD tiers account for 87 of the 97 additional matches. The Broken QR mean includes its exploratory images. The QR-DN1.0 mean was slightly higher even with five more matches.

## Saved inputs

We replayed these additional sets with the Native host reader. The 92 full-size photos and 22 field photos were restored from the private archive. We used the same whole-set order as above. Both passes contribute to the totals. The field grader expects a specific QR. On one photo both readers selected another visible QR confirmed independently with ZXing-C++. We counted each such return as a target mismatch. At 42 ms this occurred once for 0.5 and twice for 0.6. Offline it occurred twice for each version.

| Whole set | Targets | Matches | Gains / losses | Mean ms | Late calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| External, 42 ms | 4,552 | 2,662 → 2,654 | 1 / 9 | 17.32 → 17.40 | 64 → 127 |
| Full size, 42 ms | 184 | 156 → 165 | 18 / 9 | 18.37 → 16.51 | 16 → 9 |
| Full size, Offline | 184 | 184 → 184 | 0 / 0 | 15.33 → 29.14 | — |
| Field, 42 ms | 44 | 38 → 42 | 5 / 1 | 14.35 → 8.33 | 2 → 0 |
| Field, Offline | 44 | 42 → 42 | 0 / 0 | 7.21 → 6.34 | — |

The External set lost eight matches overall. None of the individual losses repeated in both passes. In the slower 0.6 pass, 103 of the 2,276 calls returned late. Full-size Offline recall held at 92 of 92 in each pass, but mean time increased. A separate Offline comparison alternated readers in short shuffled blocks of those same photos. All 184 targets per reader still matched. Its mean was 12.21 → 11.97 ms and its p95 was 29.09 → 23.86 ms.

### Separate sweeps at 42 ms

The next two sweeps ran the control, an earlier development build and the frozen version, then reversed that order. We report the two control and two frozen passes. The last three rows reuse the same fast-motion recordings. We reset the reader per frame for the cold run and kept state within each presentation for the tracked run. The early subset overlaps the cold run. Timing includes all calls.

| Group | Targets / calls | Pass 1 | Pass 2 | Total in time | Mean ms | Late calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 1,024 / 1,024 | 493 → 437 | 491 → 496 | 984 → 933 | 10.25 → 14.97 | 0 → 25 |
| Holdout | 256 / 256 | 111 → 107 | 109 → 104 | 220 → 211 | 14.35 → 16.49 | 0 → 4 |
| Views | 576 / 576 | 277 → 277 | 277 → 278 | 554 → 555 | 7.19 → 8.61 | 0 → 0 |
| Optics | 960 / 960 | 343 → 354 | 341 → 356 | 684 → 710 | 15.04 → 14.07 | 7 → 1 |
| Mobile | 184 / 184 | 88 → 91 | 71 → 91 | 159 → 182 | 15.67 → 9.42 | 6 → 0 |
| Extreme | 6 / 6 | 3 → 1 | 1 → 3 | 4 → 4 | 28.80 → 26.97 | 0 → 0 |
| Stationary | 1,060 / 1,104 | 530 → 530 | 530 → 530 | 1,060 → 1,060 | 6.25 → 6.33 | 0 → 0 |
| Right-side capture | 1,068 / 1,112 | 433 → 432 | 424 → 430 | 857 → 862 | 14.00 → 14.28 | 2 → 3 |
| Motion | 252 / 380 | 96 → 95 | 94 → 96 | 190 → 191 | 22.96 → 22.85 | 0 → 3 |
| Fast, cold | 678 / 678 | 48 → 132 | 43 → 132 | 91 → 264 | 35.72 → 29.15 | 37 → 0 |
| Fast, tracked | 678 / 678 | 67 → 149 | 67 → 145 | 134 → 294 | 32.64 → 24.90 | 8 → 0 |
| Fast, early subset | 144 / 144 | 7 → 28 | 7 → 28 | 14 → 56 | 36.10 → 29.84 | 0 → 0 |

Fresh fell from 984 to 933 in-time matches and Holdout from 220 to 211. Fresh varied by 59 matches between the two 0.6 passes. There were 25 late returns on Fresh in 0.6, two with a match. Even removing the deadline from scoring would leave a loss in this run. The two passes reused the same surfaces.

### Interleaved blocks at 42 ms

To reduce the effect of changing load, a second experiment alternated readers within shuffled blocks of independent inputs, usually 12 at a time. Each version ran each block twice in opposing orders. Time and late columns include context frames and negatives. Target matches exclude them. Some groups reuse the same underlying photos or synthetic surfaces. Do not sum these rows as independent trials.

| Block group | Targets / calls | In time | Gains / losses | Mean ms | p95 ms | Late calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 1,024 / 1,024 | 968 → 977 | 14 / 5 | 13.57 → 13.07 | 37.89 → 35.20 | 8 → 5 |
| Holdout | 256 / 256 | 201 → 207 | 9 / 3 | 18.67 → 17.76 | 39.59 → 39.03 | 8 → 4 |
| Views | 576 / 576 | 551 → 555 | 4 / 0 | 9.39 → 9.76 | 33.44 → 32.47 | 0 → 0 |
| Optics | 960 / 960 | 695 → 704 | 13 / 4 | 15.20 → 14.78 | 39.05 → 39.03 | 4 → 7 |
| Mobile | 184 / 184 | 180 → 181 | 2 / 1 | 12.32 → 12.33 | 27.66 → 28.45 | 0 → 0 |
| Full size | 184 / 184 | 166 → 171 | 10 / 5 | 15.69 → 14.72 | 39.15 → 38.72 | 5 → 4 |
| Extreme | 6 / 6 | 6 → 6 | 0 / 0 | 25.61 → 25.73 | 34.47 → 36.47 | 0 → 0 |
| Stationary | 1,060 / 1,104 | 1,055 → 1,053 | 5 / 7 | 7.96 → 7.86 | 28.70 → 32.52 | 6 → 0 |
| Right-side capture | 1,068 / 1,112 | 854 → 860 | 10 / 4 | 15.47 → 15.04 | 39.02 → 39.01 | 10 → 8 |
| Motion | 252 / 380 | 185 → 187 | 4 / 2 | 24.99 → 24.54 | 39.02 → 39.02 | 2 → 3 |

Fresh and Holdout changed direction under this ordering, with nine and six additional matches respectively. Stationary lost two matches overall. One of the lost inputs failed on both repeats. The whole-set and block tests changed order, process lifetime and background load together. They cannot isolate the effect of any one of those factors.

### Earlier timelines on the Mac

A separate Native replay used **two older recordings** at their recorded pace. Each included 12 high-speed presentations. Two passes gave 48 opportunities per version, with the 0.6 passes between the 0.5 passes. The clock starts at the first scored request of each presentation. These exposures and timings differ from the Android comparison below.

| Native host | 0.5 | 0.6 |
| --- | ---: | ---: |
| On-time fast frames out of 678 | 156 | 295 |
| Presentations acquired out of 48 | 46 | 48 |
| Acquired on the first scored exposure | 4 | 22 |
| First return p50 on successes, ms | 511.54 | 118.97 |
| Mean capped at 1 s, including misses, ms | 519.10 | 311.50 |
| Late calls across both timelines | 2 / 3,440 | 1 / 3,440 |

The winning call itself took a median of 9.22 → 8.95 ms. The larger difference came from acquiring a symbol on an earlier exposure. This result does not estimate a new camera's acquisition time.

A separate diagnostic sampled process and caller CPU at clock checks during one paced Mac replay of both recordings. Six of 1,720 calls were late, all misses. Each used less than 42 ms of process CPU. In the longest call (91.49 ms), a 59.77 ms interval accounted for 2.76 ms of process CPU. Instrumentation adds work. These host intervals do not explain delays on the phone.

## Android

A Samsung SM-S938N faced the same display with its rear 1× camera. A separate test application used each version's Adaptive release AAR. We ran 0.6, 0.5, 0.5, 0.6. Each pass showed one folded Axis 22 L7 symbol twelve times at high speed (±72 display points at 2.3 Hz), three times slowly and three times at rest, with negative intervals. These are correlated repetitions of one symbol on one phone.

A presentation succeeds if the SDK returns the expected payload on a call lasting at most 42 ms. [First-return latency](../apps/field-android/bench/score_optical.py) runs from display onset through capture, scheduling and the winning SDK return. To exclude a previous or subsequent target, we use exposures at least 75 ms from either transition. The steady-frame score uses 250 ms at each end. The strict count also requires every earlier eligible SDK call in the presentation to meet its deadline.

| Live fast movement | 0.5 | 0.6 |
| --- | ---: | ---: |
| Presentations acquired | 14 / 24 | 24 / 24 |
| Acquired within 500 ms | 8 / 24 | 24 / 24 |
| Acquired with every call on time | 14 / 24 | 23 / 24 |
| First return p50 / p95 on successes, ms | 477.46 / 1,794.90 | 249.80 / 467.46 |
| Mean time capped at 1 s with misses charged 1 s, ms | 725.02 | 298.47 |
| Steady frames correct in time | 60 / 341 | 360 / 918 |
| Median interval between analyzed exposures, ms | 99.96 | 33.32 |

Both versions acquired all six slow and all six stationary presentations. Across **all** scenes and transitions, SDK mean / p95 changed from 30.78 / 39.76 to 28.53 / 39.18 ms. Median time rose from 32.57 to 34.93 ms. The number of late calls was 0 / 1,715 → 1 / 2,982. We saw no wrong reads or false positives in the steady windows.

The late call returned no symbol after **42.927 ms**. The engine reported 42.833 ms. Its second lattice observation began at 30.155 ms with 8.845 ms of search time left. Preparation and site detection reached the next checkpoint after 12.624 ms, including 1.994 ms for preparation. The reader recorded interruption before a completed graph. The remaining 0.094 ms outside the engine explains little of the overrun. We cannot apportion the site interval between computation and waiting from these timestamps.

### Holding the input sequence fixed

The [camera admission logic](../apps/field-android/src/main/java/dev/qristal/field/Acquisition.kt) samples local motion before throttling. A scene change can open a 250 ms burst. This gives the reader more exposures. We also replayed one recorded 857-frame Gray8 stream twice per SDK, in 0.5, 0.6, 0.6, 0.5 order. The direct buffer used a 960-byte stride and 120-byte offset. The replay preserved intervening frames and the scheduled gaps. Its first-return clock starts at the first scheduled eligible input. Do not subtract a replay latency from a live latency.

| Identical inputs on the phone | 0.5 | 0.6 |
| --- | ---: | ---: |
| All targets correct in time | 199 / 506 | 235 / 506 |
| Fast frames correct in time | 75 / 336 | 98 / 336 |
| Fast presentations acquired | 21 / 24 | 19 / 24 |
| Fast presentations acquired within 500 ms | 12 / 24 | 13 / 24 |
| First return p50 on successful fast presentations, ms | 308.49 | 308.71 |
| Capped mean with misses, ms | 446.00 | 500.64 |
| All SDK calls, mean / p95 ms | 34.78 / 40.01 | 33.81 / 39.68 |
| Late SDK calls including transitions | 2 / 1,714 | 4 / 1,714 |

Of 24 fast presentations, 17 succeeded in both versions, four only in 0.5 and two only in 0.6. Follow-up successes after acquisition increased from 54 to 79. The increase in successful frames therefore coexists with a loss of first acquisitions. There were 82 gains and 46 losses over all target frames, including 55 gains and 32 losses at high speed. Neither SDK produced a wrong read on the scored inputs. The live comparison measures the application and SDK together. It cannot establish an SDK-only improvement in acquisition.

## Budget reversals

On 21 selected inputs we replayed the [Native action clock](OBSERVATION_DESIGN.md#replay-one-trace) at 16, 17, 20, 21, 27, 42, 43, 45, 46 and 60 ms. We priced newly reached actions before rescoring each version on the same table. We compared the actual sets of successful inputs between adjacent limits. The 0.5 reader lost the same curled image at both 21 → 27 and 42 → 43 ms. We saw no such loss with 0.6 in this experiment.

With additional time, a scale change or a second fit could take priority over an independent observation. The [competitive window](OBSERVATION_POLICY.md#time-for-competing-observations) now preserves the admission horizon and can protect a displaced observation after a saturated detector and a conflicting graph. On a separate 16 through 60 ms sweep for that image, 0.6 first read it at 17 ms and retained it at every subsequent integer deadline. This is a test of the selected path and costs. Actual clocks, execution order and completion points can still produce reversals.

## Limits

The [roadmap](ROADMAP.md) retains the outstanding work on cancellation, missed first acquisitions, competing observations and independent coordinate checks. A correct payload can coexist with large errors in the sampled geometry. A local verification certificate covers only the alternatives and evidence actually tested. The experiments do not establish universal timing, absence of false positives or complete geometric recovery.

## Reproduce the public runs

Use a Rust toolchain with the Wasm target, Node 24 or later with TypeScript support, `sharp` in `bench/` and `uv` for QR-DN parquet ingestion. Run from the project root. Save work under `target` to preserve the tracked Analytic Wasm and reference reports.

```sh
rustup target add wasm32-unknown-unknown
npm --prefix bench install --no-save --package-lock=false sharp
mkdir -p target/measure
RUSTFLAGS="-C target-feature=+simd128" cargo build --locked \
  -p qristal-wasm --target wasm32-unknown-unknown --profile wasm-release \
  --features adaptive-lattice
node bench/run-arena.mjs --workers 4 --adaptive-lattice \
  --wasm-file target/wasm32-unknown-unknown/wasm-release/qristal_wasm.wasm \
  --out target/measure/arena.json
node bench/run-grand.mjs --tier standard --workers 4 --adaptive-lattice \
  --out target/measure/grand.json
cargo test --locked --release --manifest-path bench/Cargo.toml \
  -p qristal-bench --features adaptive-lattice axis28_rigid_so3
```

* [Arena](../bench/run-arena.mjs) requires a prepopulated `QRISTAL_BENCH_CACHE`. Place the pinned checkouts and BoofCV data under `external-qr-datasets/` and the 514 rendered files in `competitor-arena/synthetic-514/`. The manifests alone do not include those images. The runner verifies the external Merkle root. Third-party observations under `competitor-arena/results/` are optional.
* `node bench/run-grand.mjs --tier regression` delegates to Arena. Supply the same `--adaptive-lattice`, `--wasm-file`, `--workers` and `--out` arguments as in the Arena command above. The standard Grand tier runs Native only.
* [Grand](../bench/run-grand.mjs) fetches sources on a cache miss and stores shards in `QRISTAL_GRAND_CACHE` or `bench/.cache/grand/`. Upstream availability and access terms apply. Both runners write to `bench/.cache/reports/` by default. Grand includes only channel and coordinates for each ungraded discovery. The optional `--include-exploratory-payloads` flag is for private analysis. Keep such reports out of Git.
* The commands reproduce the standard protocols. The interleaved lanes, clock replays and private phone measurements were separate experiments. The public record contains aggregates and binary checksums. It excludes camera frames, field locations and recorded payloads.
* Check `observationPolicy` in both reports and `wasmObservationPolicy` in Arena. For Analytic, omit `--adaptive-lattice` and use the default Wasm file. Recompute both arms on the same host and label repeated inputs. Wall times, deadline-limited scores and the optional competitor rows can vary.

The [older Arena](../bench/baselines/v0.3.0-benchmark.json) and [older Grand](../bench/baselines/v0.3.1-grand-standard.json) files retain their historical labels and grader semantics. The field tests and optical diagnostics need separate input archives. See the [recovery contract](RECOVERY_CONTRACT.md#reproducing-and-interpreting-measurements) for how to capture and validate a trace.
