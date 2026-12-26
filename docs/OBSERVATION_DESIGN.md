# How to evaluate a proposed observation

This guide describes measurements in qristal 0.6.0 and how to test a proposed change. See the [roadmap](ROADMAP.md) for rollout criteria, the [engine](ARCHITECTURE.md) for existing paths and the [recovery contract](RECOVERY_CONTRACT.md) for what callers can rely on today.

The question for a frame is which physical measurement can change a decision before the reader must return. A measurement can resolve an address, separate two byte strings, give a block enough reliable symbols to verify a read, or improve a reported coordinate. These effects have different units and different tests.

## One decision at a time

1. **Describe the parent.** Keep the exposure, measured finders, role assignment, scale, graph revision, address map, optical samples, interpretation of the QR layout, remaining work and shared verification ledger.
2. **Offer an executable action.** Examples include revisiting an alignment pattern with a new local basis, refining a disputed address region, or obtaining another grid from the sensor. Record which cells the action might affect and what evidence it shares with earlier work.
3. **Ask a specific question.** Select a target such as a complete word, bytes under a stated parser, or a bound on spatial error. Identify the possible causes of error. Request an exact result, a bound in a stated direction, or a witness. An incomplete search may leave the answer unknown.
4. **Price and schedule the work.** For each eligible implementation include setup, live memory, time to the next safe pause and time to commit or suspend and return. Reuse the current scheduler and its interruption state.
5. **Bind the result to the actual samples.** Record the measured sites, optical taps, centers and signed scores. Recompute the affected constraints when those differ from the proposal. Keep the original receipt if a proposed correction fails.
6. **Run the existing verifier.** Preserve the winning samples and the real cost of each trial. A diagnostic prediction cannot grant a trial, refund one or approve bytes.

### Ownership

| Existing location | Proposed responsibility |
|---|---|
| [Finder observations](../crates/qristal-vision/src/engine/observations.rs) and [lattice entry](../crates/qristal-vision/src/engine/lattice.rs) | Carry the two or three measured anchors, the alternative roles and the inferred locations separately. |
| [Graph optimization](../crates/qristal-vision/src/lattice_transport/optimal_face.rs) and [registration](../crates/qristal-vision/src/chart_atlas/registration.rs) | Report relative stability for a stated objective, reference and allowance. Distinguish a movement witness from an untested vertex. |
| [Remeasurement](../crates/qristal-vision/src/chart_atlas/remeasure.rs) and [edge fitting](../crates/qristal-vision/src/chart_atlas/edge_fit.rs) | Translate a diagnostic into an available sensor operation, identify its dependencies and verify any replacement. |
| [Block evidence](../crates/qristal-codec/src/block_evidence.rs) and [syndrome reduction](../crates/qristal-codec/src/syndrome.rs) | Answer questions about partial observations in the original bit coordinates. Preserve block identity and any common variables. |
| [Frontier](../crates/qristal-vision/src/engine/transport/frontier.rs), [scheduler](../crates/qristal-vision/src/scheduler.rs) and [budget](../crates/qristal-hal/src/lib.rs) | Own the cursor, choice of execution, measured consumption, cancellation and final outcome. |
| [Policy](OBSERVATION_POLICY.md) | Order available actions. Keep an independent Analytic control and compare complete policies separately from changes to one fitted component. |

### Sharing work and evidence

A cached computation requires matching input samples, filter neighborhood, layout, precision, rounding, ordering and numerical contract. Shared computation can support several interpretations of the same evidence. The role, origin, address revision, block mapping and assumptions in each interpretation must still match before carrying a conclusion over.

A new filter on an existing frame can supply a new statistic while retaining the same physical error. A new frame may share a persistent obstruction or introduce a new one. Check identity, visibility and registration before connecting exposures. Carry only the permitted proposals and constraints, with their provenance. Measure fresh optical values for the new exposure.

## Three checks that rank alone cannot answer

**Can the verifier use the observation?** For a fixed, consistent binary block let `U` denote its erased bits, `H_U` the parity columns on those bits and `m` the number of check rows. Define

```text
remaining degrees of freedom  ν(U) = |U| − rank(H_U)
remaining check dimension     ρ(U) =   m − rank(H_U)
```

If an exact reread supplies `J` and leaves `R = U \ J`, the decrease in `ν` plus the increase in `ρ` is `|J|`. Even when `ν` is already zero, measurements can complete erased symbols and affect which decoding paths can run. Neither dimension is a balance in the verification ledger. Use a per-block count as a baseline and compare against exact rank and actual trial outcomes. A bound on rank gain can skip redundant rank calculations for that objective only.

**What would separate competing answers?** For each pair of admissible explanations with different target values, consider where both predict an uncompromised reading and disagree. Under arbitrary corruption inside each stated support, a set of readings distinguishes the pair if it intersects that set of positions. A single position must work for every pair. A patch can use different positions for different pairs. Keep all compatible physical causes of an error pattern until this check is complete. For coupled optical effects, compare the joint possible outcomes of the action. After observing a value, restrict the question to explanations consistent with that value. If a presumed reliable bit can be wrong, the earlier answer may no longer hold.

**Where is the code?** An optimum of the integer address problem is conditional on its edges and anchors. A decoded pattern can guide optical registration. Only measurements at the proposed coordinates can support another read. Preserve the original sampling method. If an adaptive statistic is needed for a direct sample, obtain it from the image and account for verification. Test local errors and unsupported regions separately from overall RMS. Repeated agreement on bytes supplies no physical error bound.

### A shared calculation with two different conclusions

For each point outside a stated tolerance, list the actions that can move it. For each pair of competing messages, list the actions that can distinguish them under the observation model. Use action IDs from the same parent state. In either family, meeting a smaller set also meets every set containing it. Keep the smaller requirements and retain the source of each one.

For geometry, touching every affected point is necessary. A single correction adds the same displacement scaled by a known weight at each point. With fixed nonnegative weights and axis-aligned tolerances, intersect the allowed displacement intervals on each axis. One immovable point or two incompatible intervals can rule out that correction for this spatial target. A feasible vector still has to be measured. For message separation, hitting every requirement suffices only when each listed observation really separates the two outcomes under its assumed faults. Keep both conclusions scoped to their targets. A failed spatial check cannot suppress a byte read.

## Example of a decision inside the current reader

Consider a grid that the reader could not decode. The [reread path](../crates/qristal-vision/src/chart_atlas/remeasure.rs) examines block conflicts and may repair the address field first. If that does not yield a result, the reader can try an alignment pattern. Keep this order in the control. Give credit to the first action that produced verified bytes.

The diagnostic erasure set includes both missing corner support and weak optical measurements. If the support stays fixed, its missing positions remain erased in that diagnostic. They set a lower bound on the remaining diagnostic degrees of freedom. The [optical verifier](../crates/qristal-vision/src/chart_atlas.rs) can still read a corrected grid. Its inputs include the measured adaptive or global scores. Zero possible gain in diagnostic rank cannot rule out this result.

Track which samples moved, which raw intensities changed and whether the global brightness range changed. A different global threshold can change the sign or reliability of a distant module even when its local window is identical. Compare all affected scores against full resampling before reusing any previous value. A short list of watched locations in a trace may omit such changes.

Use the following comparisons to locate the next useful change.

1. **Availability.** Count missed entries and states with zero, one or several eligible locations. In development replay, force each eligible location from the same parent through verification. When all arms finish, count how many misses no choice could rescue. Keep unknown outcomes separate.
2. **Choice.** Among states where at least one location worked, measure the successes lost by the current order. Compare coverage and block counts with evidence for a displaced pattern and the size of the region that the existing correction can move. A covered pattern may disagree with the template without providing any useful displacement. Preserve both gains and losses.
3. **Execution.** Compare the original choice, computing a new score while retaining the original choice, and acting on that score. On the real clock include the whole cost of the new calculation, any extra optical work, verification and return. Recheck the first point of divergence. Changes on frames that never entered this step need a different explanation.

Keep these comparisons in the existing measurement and verification path. A successful single-action replay only establishes what that action could do from that state. For a continuing search, measure the resulting schedule through return.

## Learning from a second view

An edge can represent one printed step in two views while the initial guesses span one step and two steps. Its required corrections differ. Match visible printed points, orient each edge consistently, recover its relative displacement in the common axes and then compute a correction relative to each view's own guess. Record missing and ambiguous correspondences. Two views can agree on the same wrong origin.

Hold the anchors and available candidates fixed when measuring the value of an edge score. Vary these controls separately before testing the complete policy. Compare a refit of the existing model, independent augmentation, matched views and shuffled correspondences with equal training budgets. Report absolute and relative address errors as well as timely first reads on unseen parents. Keep the resulting scores outside the verification decision.

## Execution and evaluation

A logical action keeps one identity through admission, suspension and completion. Charge each actual trial once. An interrupted action retains a cursor or records why work was lost. The next logical time window within a frame shares the frame ledger. A bounded queue must expose lost alternatives before anyone can claim exhaustive coverage.

For a fixed action clock, preserve the order of eligible work through common budget steps, including decisions inside an action. Compare the first verified result and its receipts. On a real clock, measure both directions of change across deadlines and report misses, late answers and incorrect answers. Group repeated frames by presentation.

Choose a computational layout only after establishing the query semantics. Start with existing block reduction. Compare direct rows, reconstruction from the reduced syndrome and transposed bit planes on the same physical positions. Include build cost, reuse, the last partial word, wider dimensions, memory limits and interruption. Check full outputs and decision order against a scalar reference before timing. A faster inner loop needs a separate demonstration of earlier verified returns.

## Running the development reader

The current implementation keeps one reader and one verification budget. It exposes interventions through a reader-local plan and keeps the research records outside the SDK wire format. A normal reader follows its configured [observation policy](OBSERVATION_POLICY.md). The [recovery contract](RECOVERY_CONTRACT.md) still applies to each attempt. These switches are for development. The public SDK wire format stays unchanged.

| Question | Intervention in the reader | What is measured |
|---|---|---|
| Which finders support a proposed frame? | [Measured anchors](../crates/qristal-vision/src/engine/lattice/anchors.rs) carry two or three measured rings with assigned roles. Projected points can orient the image window. | The role mask counts only observed rings. Detector work can be shared within an exposure when the sampling domain agrees. Address and verification history stay with each candidate. |
| Does another registration read the same code? | A shadow read starts at the original direct centers, resamples the camera and checks the proposed registration on the same ledger. | Original and proposed samples have separate records. A passing read cannot certify coordinates in an extrapolated region. The shadow check spends time and trials and cannot replace the returned samples. |
| Which site can change the next verification? | [Block evidence](../crates/qristal-codec/src/block_evidence/observation.rs) prices a proposed support. [Site ordering](../crates/qristal-vision/src/chart_atlas/remeasure/order.rs) takes place in the existing reread. | Compare rank gain, remaining bits, completed symbols, feasibility and the actual change after resampling. A forecast assumes the queried bits become known. Recalibration may change a cell outside the proposed patch. |
| Can a different reliability order recover a clipped image? | The [illumination estimator](../crates/qristal-vision/src/llr_sampler/conditional/illumination.rs) proposes tiers near a detected saturation level. The ordered read uses the original adaptive samples and existing verifier. | Preserve hard signs, charge the trial and retain the source identity. Compare before and after the usual motion attempts. A changed order can spend a later opportunity. |

### Replay one trace

Build the development binary from the repository root. Use a private directory outside the checkout for recordings. Sample planes and expected byte strings can contain recoverable user data.

```sh
work=$(mktemp -d)
cargo build --manifest-path bench/Cargo.toml -p qristal-bench \
    --release --locked --bin gray8_receipts \
    --features action-clock,adaptive-lattice,observation-study \
    --target-dir "$work/target"
reader="$work/target/release/gray8_receipts"
```

Set `frames` to a tab-separated file without a header. Give each row a unique key, path to the Gray8 plane, byte offset, width, height and expected bytes in hexadecimal. The [replay driver](../bench/replay_observations.py) resolves relative plane paths from the manifest directory. A dash marks a scored negative and a question mark marks unscored track context. An optional track and start interval in microseconds follow that field. The driver preserves track order and engine lifetime. It does not pace the calls.

```sh
python3 bench/replay_observations.py "$reader" "$frames" "$work/paired" --deadline 42
```

The driver measures a cost table, then runs the reference policy with recording off and on. It clears inherited `QRISTAL_*` options and disables the saturation experiment. Pass `--control PATH` for a separate reader built with the same policy and action clock. To repeat the same comparison use a **new** output directory and `--script "$work/paired/actions.log"`. Keep inputs immutable during the run.

Use `--transition-costs` when an intervention can insert or skip an action. A time measurement covers the interval **since the previous recorded action**. Suppose A to C originally took 10 ms. If the experiment now records B between them, charging A to B and then charging all 10 ms again at C would count some work twice. With this option C needs a separate price from B. The normal missing-price rules apply.

Transition mode also records the end of ring candidate collection (`optics/ring-candidates`) and the projected pose before rectification admission (`optics/projection`). This lets the next budget check see work already spent. Neither event means that the next operation ran. The default endpoint table retains its original boundaries. Use the same event set for both readers and freeze one shared table, including any supplemental prices, before comparing them. A different price for a previously unmeasured interval can change the answer even when the reader is unchanged.

The [benchmark clock](../bench/crates/qristal-bench/src/bin/gray8_receipts/action_clock.rs) writes `current|previous` in the action column of C and B rows. Both names include the occurrence number. The first action has an empty predecessor, even on a continuing track. Track history is checked separately. A table can contain several prices leading to the same endpoint. A single execution must visit that endpoint at most once. The [auditor](../bench/validate_receipts.py) checks the chain as well as its charges.

Existing tables use only the current action. The reader detects the format of a supplied table and rejects mixtures. Passing both `--script` and `--transition-costs` requires a table recorded with interval keys. Run a new measurement to change formats. A valid interval identifies two boundaries. It cannot show whether an unrecorded step, thread wait or time check between them changed.

Only a successful comparison writes `verified.json`. It includes SHA-256 digests of the manifest, selected planes in order, both binaries and action table. The driver checks every charged action against that table and each returned target payload against the manifest. The count of matches is descriptive. Identical misses pass an equivalence check. Inspect the individual results and the [sample audit](../bench/observation_samples.py) before drawing conclusions about recovery. For elapsed time use a separate run without the action clock.

With a positive deadline, `matches` includes correct returns after the deadline. Use `timing.on_time` for correct returns within the logical budget. The timing record lists zero-based frame indices of late hits, late target misses, late negatives and late context separately. A deadline of zero selects the bounded offline policy and omits this timing comparison. An alignment sweep reports both `matches` and `on_time` by policy.

When the driver measures prices, it keeps the original calls and samples in `measurement/`. It writes `calibration.json` separately from `verified.json`. The former compares those calls with the scripted control. It gives the first differences in actions and charges, changed output fields and changed sample files. Its one-sided hit counts exclude track context. To inspect an existing pair, run `python3 bench/compare_observations.py --calibration MEASUREMENT CONTROL` and check the input hashes separately. A run with `--script` supplies no new measurement.

Add `--deadline-us 42000` to that diagnostic for a 42 ms comparison. The outer counts describe all correct returns, including late ones. The `timing` section compares measured return time (`elapsed_us`) with accumulated action time (`engine_us`). Inspect the two sets of zero-based frame indices separately.

* `timing.on_time_hits` lists targets read in time on just one side (`measured_only`, `scripted_only`).
* `timing.overruns` lists **all** calls over budget on one side or both (`measured_only`, `scripted_only`, `both`). The two per-run profiles distinguish late hits, misses, negatives and track context.

For example, if both readers miss a target and only the replay exceeds the deadline, the frame appears in `overruns.scripted_only`. Both lists under `on_time_hits` stay empty. A call exactly on the deadline counts as on time.

Agreement between scripted runs can coexist with a different return during calibration. The real clock advances inside each action. A scripted charge arrives at its boundary. An inner loop can cross a time check in only one run even if the action and its price match. Report these differences before attributing a change to a policy.

Calibration records the actions actually visited. By default a missing price invalidates the comparison. Pass `--fill-rounds N` to allow up to N unscored discovery passes on the control. Each pass can add only the separately measured cost of the first missing action on a frame. On a track the reader stops at the first such frame, before reporting its result or using its state in another call. The driver checks the ordered prefix and predecessor links, appends new prices to a private copy and starts again at the first row. Any other process failure stops the experiment. An older reader that panics on a missing tracked action cannot perform this step.

Inspect `calibration/added.json` for additions. Both readers must still complete every call on the frozen table. An action reached only with recording enabled invalidates the comparison. Keep the discovery output separate from scored runs. Changing the physical deadline during replay cannot estimate the cost on a slower device.

The [study recorder](../crates/qristal-vision/src/study.rs) limits each frame to 512 events and 2 MiB of accounted dynamic data. A reported omission disqualifies an equivalence claim. These are recorder limits. The reader, detector cache and caller buffers use additional memory. The [sample audit](../bench/observation_samples.py) reconstructs patch effects from stored operands. It can check that a patch was applied as recorded. Independent scene truth is needed to measure coordinate error.

For different budgets or policies, run `python3 bench/compare_observations.py --explain RUN_A RUN_B`. This diagnostic requires complete scripted calls with matching keys, populations and track boundaries. It reports zero-based frame numbers, the first changed price or ledger increment along the common action sequence and the next action on each side. A missing next action means that sequence ended. Inspect the preceding decision as well. A policy can decide to run an alternative before it records the end of the current observation. Confirm input hashes independently. The diagnostic skips sample equivalence and cannot certify a common state. Use the default comparison above for recording on versus off.

### Vary one decision

Use the following environment variables only with the study binary. The [driver](../bench/crates/qristal-bench/src/bin/gray8_receipts/study.rs) reads them at startup. Omit the study directory to time a policy with recording disabled. Unset the action clock for elapsed-time measurements.

| Setting | Choices | Comparison |
|---|---|---|
| `QRISTAL_PAIR_ORDER` | `after-native`, `native-only`, `compete`, `marginal` | Omit this and the window setting for the reference path. |
| `QRISTAL_PAIR_WINDOW` | `original`, `symmetric`, `enclosing` | A window without an explicit order selects `after-native`. |
| `QRISTAL_PAIR_SHARE` | `1` | Compare identical windows with and without detector reuse. |
| `QRISTAL_REGISTRATION` | `off`, `shadow` | Keep the original winning read and record the proposed fit separately. |
| `QRISTAL_ALIGNMENT` | `skip`, `current`, `price`, `coverage`, `rank`, `binary`, `symbol`, `mixed`, `optical`, `translation`, `area`, `site-N` | `price` computes the forecasts while keeping the existing order. `site-N` changes the first choice of each frame only. |
| `QRISTAL_RAIL` | `off`, `before`, `after` | Default is off unless built with `rail-observation`. |

The Rust `observation-policy` feature allows `VisionEngine::with_observation_plan` without the recorder. `ObservationPlan::AFTER_MOTION` selects the saturation experiment with the reference finder policy. For a matched Adaptive comparison, use `--adaptive-lattice` on the Arena or Grand runner and add `--rail-observation` only for the treatment. Build its separate Wasm file with `node packages/web/build-wasm.mjs --adaptive --rail-observation`. The web runner checks the loaded policy. For Android use `-PqristalLearnedLattice=true` with an Adaptive reader and add `-PqristalRailObservation=true` for the treatment. The separate `-PqristalPairObservation=true` experiment changes finder opportunities and should stay off during that comparison.

Use [paired recovery](../bench/paired_recovery.py) for single-symbol elapsed-time comparisons. Supply a grouping table with a header containing the tab-separated fields `key`, `parent` and `presentation`. Give a series of calls on the same target the same presentation, in contiguous order. Keep transformed copies and repeated runs together under one parent. Preserve misses, late returns, wrong payloads and false alarms. Compare cold and continuous readers separately. A replay can isolate a decoder difference. A camera run adds changes in exposure, focus, frame delivery and processor availability.

Keep each TSV with its matching `.log` file. The default `--clock wall` rejects detected action traces. Pass `--clock measure` for a set of instrumented physical calls, or `--clock scripted` for a set of complete logical traces. Both require matching logs throughout. The output identifies the selected input column in `time_field`. A standalone TSV cannot establish the clock that produced it.

### Attribute the first alignment decision

For cold frames, the [replay driver](../bench/replay_observations.py) can run the entire comparison with one study executable. Supply a grouping table and name the interventions. The current policy is always included. For example, compare skipping alignment with forcing either of the first two entries in the ordered table.

```sh
python3 bench/replay_observations.py "$reader" "$frames" "$work/sweep" \
    --groups "$groups" --alignments skip site-0 site-1 --fill-rounds 16
```

Each discovery pass records the first missing action per frame. Only its measured duration can extend the table. The driver preserves existing prices, records additions in `calibration/added.json` and excludes discovery outcomes from the comparison. A positive `--fill-rounds` limits these passes per policy. The default of zero requires complete coverage immediately. After freezing the table, every arm runs again with recording off and on. An unpriced action, unexpected return, changed input or missing evidence prevents the final `verified.json`. Use the final `actions.log` with `--script` and no discovery to repeat the experiment.

Inspect each policy's JSON for frame-level outcomes. For ordinal interventions `sites.json` bounds immediate verified returns over the first recorded dictionary. Untested eligible entries can widen the interval. The scripted costs refer to action identifiers. A change in the amount of work within an identifier requires separate timing.

Use two recorded runs of independent frames, with the same binary, input order and complete action costs. Set `QRISTAL_RAIL=off` in both runs and vary only `QRISTAL_ALIGNMENT`. Retain the raw planes from both. Pass the grouping table above to [the decision comparison](../bench/observation_pairs.py).

```sh
python3 bench/observation_pairs.py "$work/current" "$work/skip" \
    --groups "$groups" --deadline-us 42000 > "$work/alignment.json"
```

The comparison checks the event sequence through the parent, the ordered dictionary of sites and their original weights, the account, and the actual centers, taps, LLRs and support. A one-sided or unreached choice stays in the frame population. Compare actions only in the paired subset. A subsequent successful frame return can belong to a different attempt. In particular, `verified` is null for an unstarted verification or an interrupted attempt without a result. `sampled` can be true even when the format or incremental update could not be resolved.

`script_delta` counts elapsed microseconds, evaluations, trials and spent Q48 units from selection through the attempt. Pricing before selection has its own `pricing_script_us` field. The action clock advances at recorded boundaries. A zero delta can include work between two such boundaries. Measure physical cost separately with the clock disabled.

To separate a poor ranking from missing options, replay the same parent once per index using `QRISTAL_ALIGNMENT=site-0`, `site-1` and so on. Indices refer to the complete row-major list of alignment patterns at that decision. A zero-weight or out-of-range entry produces no search. It cannot shift the choice to another site or a later decision. All subsequent choices in that exposure use the reference order. Every run uses the actual detector and verifier.

For example, run `python3 bench/observation_pairs.py --sites "$work/current" "$work/site-0" "$work/site-1" --groups "$groups" --deadline-us 42000`. Use one directory per intervention. The output bounds the number of reached frames where at least one available first choice would immediately verify a patch on this replay. An untested, incomparable or interrupted choice keeps that frame in the upper bound. A completed search without a displacement supplies no patch and has no verification label. A later read cannot increase the lower bound. This comparison uses the recorded choices and clock only. It does not establish that an image is undecodable.

### Separate local motion and exposure calibration

The [optical audit](../bench/observation_samples.py) rebuilds every Adaptive U, V and O response from the recorded taps. It checks the global percentiles, clipped 11×11 local mean, missing-tap fallback and binary32 rounding against all stored LLR bytes. This check applies to the unattenuated remeasurement grid.

For a matched U/V pair, pass two dictionaries containing the raw `raw` and `llr` file bytes to [`cross(parent, child)`](../bench/observation_calibration.py). The two rows use old and new taps with their respective local means. The two columns use the old and new global midpoint and scale. Both diagonal entries must reproduce the reader. The other two entries are offline interventions. Recompute block statistics for one fixed format first, then vary the format estimate separately. The off-diagonal grids carry no verification authority or execution charges.

#### Which distant signs could share one exposure?

Take a module whose tap $x$ and local mean $a$ stay fixed. In exact arithmetic its unclipped score under midpoint $m$ and positive half-range $h$ is

$$
\ell(m,h)=\frac{9(20x-13a)-63m}{40h}.
$$

At a fixed $h$ the score decreases with $m$. The sign cannot change in opposite directions at two such modules when both use the same midpoint change. A change of $h$ alone can cross the magnitude threshold without reversing the sign.

For $m\in[l,u]$ and $0<h\le H$, a dark sign is known throughout when $\ell(l,H)\le -1$. A light sign is known throughout when $\ell(u,H)\ge 1$. The evaluator's `Exposure.fixed_signs` uses the endpoint computations with binary32 rounding. Supply conservative, representable bounds and clear support wherever a local measurement can change. This includes the filter neighborhood and any site with unaccounted rounding effects. Missing local support uses the global midpoint, which also preserves the order.

Fix the layout and unmask the physical signs. Treat every other bit as unknown. For this diagnostic erasure system, an inconsistent block excludes the whole interval. If the test is inconclusive, subdivide the common midpoint range and test the intervals independently. Different separating rows can rule out different intervals. Retain any untested interval. A change to trusted signs, layout, mask, support or admissible faults requires its own coverage argument.

The [recovery proofs](../formal/lean4/Recovery.lean) establish the endpoint implication in scaled integer arithmetic and the conflict rule for a supplied cover. The rules presuppose correct bounds, layout and parity map. They do not model floating-point operations or authorize the decoder to skip error correction.

### Check a registration against independent observations

The [geometry evaluator](../bench/observation_geometry.py) reads a complete study using `verified_shadows(root)`. It matches the returned centers and LLR bytes to the original measurement and keeps the original and proposed binary64 centers separate. A rectified raster without a unique sensor center per cell is outside this test. Keep all unpaired frames in the recovery denominator.

For original centers $p$, proposed centers $q$ and true centers $t$, let $r=t-q$ and $d=p-q$. A marker $(i,y,e)$ asserts $\|t_i-y\|\le e$. A link $(i,j,c)$ asserts $\|r_i-r_j\|\le c$. Only include links with justified bounds across the surface. A jump across an occlusion may have no such bound. The accepted bits and the residual mask used for fitting supply neither assertion.

`extent(p, q, markers, links)` expects a common integer unit. Preserve the exact binary coordinates by scaling, or account for rounding in the input bounds. It propagates upper bounds on $\|r\|$ along links of cost $c$. It also bounds $\|r-d\|$ below using the markers and $\|d_i\|-U_i$, where $U_i$ is the upper bound on $\|r_i\|$. The reverse triangle inequality allows that lower bound to propagate with a loss of at most $c+\|d_i-d_j\|$ per link. The two shortest-path passes round distances outwards. Components without markers retain an unknown upper bound.

For a threshold in the same unit, `compare(threshold)` checks the peak and the number of centers strictly past the threshold separately. Each check compares the new upper estimate with the old lower estimate. A positive result is sufficient under the supplied assumptions. A negative result is inconclusive. Neither result grants permission to replace the SDK geometry or to extrapolate a boundary for the camera display.

### Comparing two errors at the same physical center

Two absolute error intervals may overlap even when one estimate is always closer. Use `extent(p, q, markers, links, paired=True)` for an offline comparison. It adds one shortest-path pass per marker to retain the direction of each measured residual. This comparison requires the same physical point on both sides. A changed address, a different visible face or an occlusion can break that premise.

For a marker at $j$, the residual at $i$ lies in a disk with center $m=y_j-q_j$ and radius $R=e_j+\operatorname{dist}(j,i)$, using the residual link costs. It follows that

$$
\|t_i-p_i\|^2-\|t_i-q_i\|^2
=\|d_i\|^2-2d_i^\top r_i
\ge \|d_i\|^2-2d_i^\top m-2R\|d_i\|.
$$

A single justified disk with a nonnegative right side proves that the proposed center is no farther away. The evaluator checks the sign before squaring. It also strengthens the old lower bound with $\|d_i-m\|-R$. Disconnected centers keep their unknown absolute error. If a disconnected center did not move, both errors are equal.

For the peak, compare the proposed upper bound against the largest old lower bound only at centers that might get worse. For the count above a threshold, subtract each certain improvement across the threshold and add each possible new crossing. A center known to be no farther away cannot add a crossing. The return field `count_change_upper` bounds this signed difference. Absolute counts remain separate.

The [Lean checks](../formal/lean4/Spatial.lean) cover the signed disk test on integer coordinates and the aggregation rules under their stated premises. They assume sound measurements and bounds. Pairwise compatibility of disks is only a necessary test. The checks do not establish visibility, joint feasibility, shortest-path implementation correctness or a bound from decoded bytes.
