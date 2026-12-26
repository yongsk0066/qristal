# 0.6 results and conditions for 0.7

See the [0.6.0 measurements](BENCHMARKS.md) and the [0.5.0 reference](BENCHMARKS_0_5.md). Both branches of the [observation design](OBSERVATION_DESIGN.md) use one geometry and verification engine. The study reader can record exact action prices, the winning optical samples, alternative measurements and the block constraints they change. It can replay a fixed sequence with a shared verification ledger.

The source now prices rival observations against a common window and protects a displaced camera scale when a compact detector reaches its site limit and the graph has excessive address conflicts. The study switches for alternate finder pairs, saturation and forced remeasurement remain opt-in. The fitted weights and the Analytic package default are unchanged. The remaining questions below govern changes to future defaults.

## Running the development experiments

The [implementation and replay guide](OBSERVATION_DESIGN.md#running-the-development-reader) connects the reader, codec and benchmark controls to the comparisons below. The default path keeps the existing lattice policy. Enable one intervention at a time. The reader can report a successful payload while a proposed registration remains unverified or a search is incomplete. Keep those outcomes separate in every comparison.

## 1. Bound work between cancellation points

In the [frozen camera run](BENCHMARKS.md#android), one of 2,982 SDK calls returned late at 42.927 ms. A second lattice observation started at 30.155 ms with 8.845 ms left in the search window. Its image preparation ended after 1.994 ms. The next recorded checkpoint was at 12.624 ms, after site detection. The engine returned at 42.833 ms. The remaining 0.094 ms was outside the engine. The earlier 45.566 ms case left a different signature, with 3.135 ms outside the engine.

Start at the [acquisition checkpoints](../crates/qristal-vision/src/engine/lattice/portfolio.rs) and account for worker dispatch, the last completion, join, graph storage and return. Measure elapsed time and thread CPU independently. A missing checkpoint cannot identify the cause of a delay. The first replay call and the initial exposure of a moving symbol also need individual measurements.

* Compare the same inputs with the current worker width, a smaller width, earlier admission checks and both changes together. Include trace-off controls. Keep the order of reduction, evidence and verification limits fixed.
* Test the cost of reaching the next safe pause separately from the cost of finishing the whole candidate. Measure return cost by path. Check that interrupted work has exactly one owner and that a refused dispatch cannot count as a failed observation.
* Exercise 16, 42 and 60 ms on a deterministic action clock. Check first accepted bytes, centers, scores and trial charges. On the phone reverse the budget and scene orders. Report late misses, late hits, wrong answers and negative alerts separately.
* Quote the actual source plane, sensor scale, filter and crop before dispatch. Exercise an interrupted high-resolution warp. Distinguish entry into a fallback from producing a second raster. Identify the first read and each later verification separately before changing evaluation charges.
* Report the first lost action and its owner, including a deferred sibling, a replaced completed candidate and a continuation that never started. Test the same budget steps inside a proposal and at the scheduler. Keep an unobserved alternative distinct from a completed miss.

### Preserve the first verified read as the budget grows

The [action-clock test](BENCHMARKS.md#budget-reversals) recovers the two observed losses when increasing the budget. Extend it beyond the selected inputs. Include multiple simultaneous pending observations, a remeasurement and a new independent scale. Keep candidate IDs, the first differing dispatch, completion status and remaining trial counts. Compare fixed costs and real clocks separately. A successful read under a longer budget may use different coordinates or evidence.

### Separate the Web call from preceding work

The [early comparison](BENCHMARKS_0_6_STUDY.md#same-image-comparison) lost matches on seven images in both passes. All 24 targets on these repeated images returned on time in the paired Arena runs. A separate [four-worker repeat](BENCHMARKS.md#seven-images-with-earlier-losses) delivered only 43 to 55 of 72 per condition. Retain the no-Offline, same-engine and independent-engine controls. Check fresh devices and browser workers with a fixed arrival schedule. Include the 16 late Web calls, the two misses on curved 042 in the separate suites and the repeat losses on glare and brightness in Offline. Report each group of 60 symbols both by image and by target.

### Recheck the saved inputs under matched load

The [whole-set runs](BENCHMARKS.md#saved-inputs) lost eight on-time matches on External. Full-size Offline reads preserved recall at higher mean cost. Fresh and Holdout lost 51 and nine matches respectively in the separate sweeps. Recreate the first lost observation at a fixed price before changing the scheduler. Compare CPU time with elapsed time in short alternating blocks and full sweeps. Keep the original target label when another visible code wins. Report those cases separately from a payload absent from the image.

## 2. Improve first acquisition without requiring more exposures

The live fast-motion test acquired 24 of 24 presentations. On the **same recorded exposures** the 0.6 SDK acquired 19 of 24, down from 21 with 0.5. Both acquired 17, only 0.6 acquired two and only 0.5 acquired four. Each presentation has 14 scored exposures. Follow-up successes increased from 54 to 79. This can hide a delayed first read in a frame total.

Compare callback cadence and the reader independently. Replay the whole stream at a matched pace, then vary admission alone on a recorded high-rate stream. Mark the first visible ring, first eligible dispatch, first verified exposure and time of return. For the four lost presentations, replay from the same prefix with a fixed action cost and then a measured clock. Inspect whether two-finder competition, graph completion, continuation or verification was the first difference. Retest on multiple printed symbols, motion speeds and devices. Track exposure count, busy time and energy as well as latency.

Track time to first verified return, acquisitions by frame number and unsuccessful presentations. Compare cold, continuous and new-exposure runs on the same scene schedule. Also count acquisitions for which every preceding call met its deadline. Preserve gains and losses by input, including the Native offline curved subset and the remaining Axes 26–27 cases. Keep the ordinary Analytic build as a control.

Keep two specific Wasm inputs in the comparison. On curved image 042 check which measurements reach verification in each 42 ms run. On brightness image 011 identify where the third symbol disappears during the longer search. Both cases have [per-call records](../bench/baselines/v0.6.0-runtime.json). Check the Broken QR subgroup separately from the aggregate Grand score.

Carry the identities of the measured finder rings into each role assignment. Give two-ring proposals the same work and continuation accounting as three-ring proposals. Keep the inferred third location explicit. Compare the original search region with each symmetric region, then change computation sharing at a fixed region. Score individual roles as well as whole images.

## 3. Bound spatial error independently of decoding

On the 123 accepted remeasurements, 45 centers still missed by more than ten pixels. Include examples where the second measurement never ran. Separate role, pitch, relative jump, origin, missing support, interpolation and extrapolation errors with a fixed reference at each intervention. Only the evaluation harness may see the true positions.

Report center error in pixels and local module units, signed orientation, coverage and worst-case error. Preserve both sample grids and compare support against new physical folds with independent landmarks. An overlay change cannot close this investigation.

Check which sampling method produced the winning grid. Test a fresh adaptive measurement at stored direct-read centers, under the same verification ledger. Measure the cost and spatial effect of the proposed registration before allowing it to replace any published geometry. Retain regressions where mean error falls and a corner moves farther from the reference. A fixed address in the current optimization problem still needs physical corroboration.

## 4. Evaluate the next observation policy

Estimate the chance of a first correct return within the remaining time for each available action. Pair an action with its omission from the same observed state. Keep incomplete solves as censored observations for cost estimation. Account for actions sharing the same optical evidence.

Split by parent surface, payload, physical capture session and template family before fitting. Group repeats and derived views. Compare Analytic, the frozen Adaptive policy and one changed component at a time. Include unseen devices and real surfaces. A policy may change the order of measurements. The [recovery contract](RECOVERY_CONTRACT.md) continues to govern acceptance and evidence.

For the next comparison, measure the existing action, omission, raw coverage, exact rank gain and remaining work at the block verifier. Keep a case where nominal rank gain is zero. Record the candidate footprint, actual optical taps, verified bytes, time and ledger separately. A hypothetical patch with perfect values supplies an upper-level diagnostic. Its utility must be checked with real measurements.

For the [alignment experiment](OBSERVATION_DESIGN.md#example-of-a-decision-inside-the-current-reader), separate misses that no eligible location can resolve from those a different order could recover. Include off-center errors, multiple simultaneous displacements, occlusion and missing corner support. Keep the profiler, the score and the choice independently switchable. Check the entire recalibrated grid, including cells whose centers stayed still.

## Evidence required before changing the defaults

| Proposed change | Evidence needed from 0.6 |
|---|---|
| Rank actions with fitted cost and success estimates | Paired execution and omission from the same state, grouped evaluation on unseen parents and calibrated cost through return |
| Choose several locations or use another exposure | A real ambiguity still relevant to the requested output, an executable measurement and a tested model of shared and renewed errors |
| Specialize a kernel or retain a transposed layout | A measured bottleneck, actual reuse, complete setup and memory costs, matching decisions including ties, tails and interruption |
| Extend verification across exposures | Validated identity, remeasured evidence, explicit shared causes and an unchanged acceptance contract |

Advance each experiment independently. Leave an unsupported optimization disabled. Repeat the release comparisons on the same source revision across Native, Wasm and Android, including negative inputs and previously lost keys.
