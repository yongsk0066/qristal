# How qristal 0.6.0 reads a frame

A read has three distinct outputs. The codec returns bytes, the vision engine locates the modules that supplied the evidence, and the scheduler reports the search it could finish. A good decode can have a poor boundary. A miss under a deadline can leave viable observations unexplored.

[API examples](INTEGRATION.md) · [Recovery contract](RECOVERY_CONTRACT.md) · [Measurements](BENCHMARKS.md) · [Next experiments](ROADMAP.md)

## Follow one call

```text
strided input → luma pyramid → finder roles and poses → work queue
                                                         ↓
                                image measurements ← selected geometry
                                         ↓                    ↑
                                logical QR module grid        │
                                         ↓                    │
                                block constraints ── remeasurement
                                         ↓
                                verification → symbols and search status
```

The [engine](../crates/qristal-vision/src/engine.rs) accepts an image view and an execution policy. C, Android and Web wrap the same Rust pipeline. The [hardware abstraction](../crates/qristal-hal/src/lib.rs) supplies the clock, budget, parallel execution and numerical primitives. [Trace sinks](../crates/qristal-trace/src/lib.rs) record events as the call executes. The [codec](../crates/qristal-codec/src/lib.rs) understands QR layout, bits and error correction. Pixel coordinates and the choice of the next region stay in Vision.

### From pixels to hypotheses

The [run scanner](../crates/qristal-vision/src/finder_runs.rs) packs a dark pixel as one bit. Each word is compared with its one-bit shift, carrying the last pixel from the previous word. The set positions are the boundaries between runs. The row width closes the last run. This keeps the existing finder ratios and cross checks, including runs spanning 64-pixel boundaries. The Wasm SIMD build uses its vector comparison for packing. Other targets compare eight bytes at a time with independent byte lanes.

The [pyramid](../crates/qristal-vision/src/arena_pyramid.rs) reuses image storage across scales. Finder candidates may come from different resolutions, polarity or local crops. A triple supplies hypotheses for the top-left, top-right and bottom-left roles. Ring measurements help estimate pitch and version under perspective. Retaining several interpretations matters when a fold changes the apparent order of the corners.

[Pose packing](../crates/qristal-vision/src/pose_graph/packing.rs) keeps the directed neighbor relation. For an ordered pair of finders, a third finder can complete a triple if either member chose the other two, or the third chose both. This union produces each eligible triple once, including triangles with a long side outside the local neighborhood. A heap starts each proposal at its best possible timing score. The reader measures the timing lines only when the proposal reaches the front. It compares the measured score with the remaining upper bounds before claiming vertices. The tie break uses enumeration order. This preserves the greedy selection for a complete pass. A deadline can still cut the pass short.

[Pair completion](../crates/qristal-vision/src/pose_graph.rs) tests a second threshold when a finder ring is missing. It works on a private set of nodes. Even a rejected measurement can otherwise shift the coordinates used by a later full-resolution pass. [Observation selection](../crates/qristal-vision/src/engine/observations.rs) checks whether a runnable triple already covers the same physical pair, independent of role order. The inner and outer intensity contours have different roles. The inner contour can refine the native graph. An outer contour may move the ring center and change the version estimate, so its coordinates stay on the independent proposal. Two quadrilaterals plus a confirmed third run can support a queued native-resolution graph without first repeating full-resolution discovery. The run still counts only as a run. Two triples that share a finder do not count as two independent symbols.

The strength of a second threshold depends on the original evidence. With one confirmed ring, an unbalanced interior completion can leave both axes uncertain. The scheduler can ask for a native-resolution observation first. With two quadrilaterals and a confirmed run, a weaker outer-contour completion sharing that pair can instead yield priority to the original triple. Both hypotheses remain eligible. In a multi-symbol scan the same measured pair can support a separate read without promoting an inferred corner to a measured one.

The [scheduler](../crates/qristal-vision/src/scheduler.rs) selects both observations and geometry work. The rung names identify the computation being attempted. A call can skip rungs, interleave independent poses or return on the first verified read in single-symbol mode.

| Rung | Question | Evidence or operation |
| --- | --- | --- |
| R0 | Does the seed explain the symbol? | Probe the pose, finder rings and candidate QR sizes. |
| R1 | Can a single projective fit place the grid? | Alignment, projective sampling and rectification where needed. |
| R2 | Where does the plane bend or blur? | Fit a continuous landmark mesh, a hinge or an optical correction. |
| R3 | Can local phase or a cylindrical surface explain the residual? | Recover a displacement field and measure the resulting grid. |
| R4 | Which module does each measured site belong to? | Infer integer addresses, evaluate competing charts and query the codec for conflicting evidence. |

A conflict in a large region can justify R4 before an expensive R2 fit. The observation policy changes which views and address hypotheses receive time. Analytic is the default. Learned and Adaptive are explicit build and runtime choices. The [policy study](OBSERVATION_POLICY.md) gives the factors and training comparisons.

For an uncompressed lattice, the scheduler looks for its own direct R0 read. Both must observe the same full frame, optical plane and ordered finder coordinates. A refined seed cannot stand in for the original. The scheduler raises a matching pair to the highest queued R0 priority, keeping the sequence numbers and admission costs. The earlier seed wins the tie. A compressed lattice can lead. A large crop with insufficient resolution retains its cost-based priority.

While a lattice waits, the direct read can use a short phase check on a resolved pose. A competing seed receives a shallower probe. The reader records the probe depth with the visit so a shallow attempt cannot exhaust a later opportunity. All paths spend the same frame's verification allowance.

For a global R1 triple with fewer than two measured quadrilaterals, no version lock and no collinear override, the priority estimate includes the work of trying multiple versions. If the current hit score is $p$ and the initial list can hold $k$ versions, the estimate is the greater of the first admission cost and the price of $1 + (k-1)(1-p)$ ordinary rectifications. The estimate changes queue order only. A later measurement can add a version. The actual checks for time, evaluations and verification expenditure still apply. Explicit queue priorities take precedence.

### Spend work on the evidence used by the read

* A [periodic finder search](../crates/qristal-vision/src/geometry/periodic.rs) needs a separation of `14 + 4k` modules. In either direction the partner's coordinate has residue two classes away modulo four. The minimum error in that class along each axis gives a lower bound, even if the two minima come from incompatible spans. The search skips an ordinary triple only when these bounds rule it out. It keeps the separate two-clean-finder tests, including the diagonal case.
* The [phase sampler](../crates/qristal-vision/src/geometry.rs) calibrates the 7 × 7 tiles that can affect the structural and format tests first, including transposed reads. The tile computation still uses the common extrema. A rejected phase can stop early. A surviving one must finish the complementary tiles before the full read.
* The [projective reader](../crates/qristal-vision/src/engine/projective.rs) selects the source, sensor crop, inverse transform and interpolation rule before a read. For high-order R0 and R1 probes, [projection](../crates/qristal-vision/src/warp_nonrigid.rs) evaluates the rounded integer pixels requested by [module apertures](../crates/qristal-vision/src/llr_sampler.rs), timing and alignment. The same pixels drive the structural gate, including its distinct thresholds for missing and measured finders. Bilinear probes keep their own row arithmetic. Dense refinement still receives a complete image. The optional full raster uses the same projector after verification. Cancellation during that final pass leaves the sampled evidence available with no full image. The sampling domain can therefore be rectified even when the raster size is zero.

* [Projection scoring](../crates/qristal-vision/src/projection.rs) shares a reduced plane only within the same input generation, resident source and dimensions. An odd source width keeps the final pixel. The detector pyramid can have different rounding. A scale becomes available after its last row is complete.
* Adjacent alignment candidates differ by half a module. Their 5 × 5 stencils span nine half-step rows. A rolling buffer stores each sample on that lattice once. With $s$ half-steps per axis, the coarse search requests $(s+9)^2$ samples instead of up to $25(s+1)^2$. At $s=60$ these counts are 4,761 and 93,025. This describes the coarse search only. Scoring order, missing samples, ties and sub-module refinement still follow the measured grid.
* The same [visit key](../crates/qristal-vision/src/engine/observations/roles.rs) applies to a full frame, a crop and an enlarged image. Each local plane owns a fresh set. An identical pose in the same plane with the same probe depth and landmark permission can avoid repeating the entire read. Equal coordinates in distinct planes give separate measurements.

### Calibrate once and stop between optical operations

The [projective sampler](../crates/qristal-vision/src/geometry.rs) maps each module center and reads its luma in one pass. Only a trace request needs the center array. Each caller still specifies whether an invalid mapping rejects the pose or leaves that module unobserved. A cancelled pass cannot supply the next attempt with a partly initialized grid.

The [optical fit](../crates/qristal-vision/src/llr_sampler.rs) derives two bit planes from the codec's QR layout. One marks fixed modules and the other their expected polarity. Glare handling and the five-tap blur fit share this description. The fit walks marked centers in row-major order and accumulates eight residual sums together. The border exclusion, floating-point order within each sum and tie break stay fixed. A deeper pose probe waits until it needs this fit.

The [spectral path](../crates/qristal-vision/src/spectral_cepstrum.rs) checks the same call budget during image preparation, [transform stages and transposes](../crates/qristal-vision/src/spectral_cepstrum/fft.rs) and filter application. Interrupted transforms return no image. A subsequent attempt initializes the active scratch region from its own input. Cancellation is cooperative. A worker can still be delayed between checks, during a join or while returning results.

## Geometry and address recovery

### Continuous displacement

A straight crease with homogeneous equation $\ell^T x=0$ allows a continuous piecewise projective map. After choosing compatible homogeneous scales, the two maps obey

$$H_+ = H_- + a\ell^T.$$

The correction vanishes on the crease. This leaves three coefficients for a known line and a fixed reference plane. The [mesh](../crates/qristal-vision/src/landmark_mesh.rs) fits landmarks and the [crease search](../crates/qristal-vision/src/chart_atlas/pursuit/mod.rs) tests further lines. The rank of the constraints describes an assumed partition. It cannot establish that the partition or a predicted corner was observed.

The [surface field](../crates/qristal-vision/src/surface_field.rs) works on a 33 × 33 grid. Timing and alignment constraints anchor a residual in module units. A discontinuity can require different integer branches on disconnected regions. When a chart and a smooth displacement explain the same motion, [profile elimination](../crates/qristal-vision/src/surface_field/profile.rs) accounts for the shared tangent and its prior. The [derivation](RECOVERY_CONTRACT.md#what-constitutes-progress) holds locally, with the linearization and weights fixed. A wrong module address can survive a well-converged continuous fit.

### Integer addresses

[Lattice transport](../crates/qristal-vision/src/lattice_transport.rs) measures corners and estimates local directions. Native, refitted and rescaled views can observe the same pose. For an oversized detail region the detector may reduce resolution in eighth steps down to half size. It requires at least eight detector pixels per module when reducing. It maps sites back to the source plane for the read. Distinct view names can describe the same physical scale.

For one axis let $d_{ij}$ be a proposed signed module jump and $w_{ij}$ its weight. A graph objective is

$$\min_{z\in\mathbb Z^V}\sum_{ij}w_{ij}|z_j-z_i-d_{ij}|.$$

A spanning tree gives a quick assignment. Cycles expose inconsistent jumps. A common translation of a component leaves the energy unchanged, so [origin hypotheses](../crates/qristal-vision/src/lattice_transport/origins.rs) must still relate the component to a QR grid. With a feasible signed dual and zero gap, the [optimal face](../crates/qristal-vision/src/lattice_transport/optimal_face.rs) identifies relative motions possible at the same cost. A bad jump or role can make even an exact optimum geometrically wrong. A reciprocal estimate or another scale can then supply different observations.

[Chart proposals](../crates/qristal-vision/src/chart_atlas/proposals.rs) map integer assignments back to image locations. The [frontier](../crates/qristal-vision/src/engine/transport/frontier.rs) preserves paused probes separately from the completed probe selected for deeper repair. Coverage of an image scale says which sites were acquired. It says little about how many origins, metrics or fits have been tested.

## What the codec sees

The [block reader](../crates/qristal-codec/src/decode.rs) uses [stream indices](../crates/qristal-codec/src/tables.rs) to gather the next Reed–Solomon block directly from the measured grid. It keeps the QR bit order, signed optical samples and erasure tie order. An unsuccessful early block can end a proposal before the reader prepares all later blocks. The quotient join uses the same mapping, including unequal block lengths. Preparing fewer bytes does not grant another verification attempt.

1. A direct sampler or rectified image supplies signed soft evidence for the module grid. Dark modules have negative scores. Known structure helps compare hypotheses. The codec checks format and version as applicable, removes the mask and deinterleaves bits into Reed–Solomon blocks.
2. [Block evidence](../crates/qristal-codec/src/block_evidence.rs) represents reliable bits, unknowns and permitted changes. In the binary image of a parity check $H$, unknown positions $U$ can explain a syndrome $s$ exactly when $s\in\operatorname{im}H_U$ for a fixed assignment with no other errors. A positive error allowance needs its own support search.
3. The [block solver](../crates/qristal-codec/src/binary_nullspace.rs) eliminates local unknowns. The [quotient join](../crates/qristal-codec/src/quotient_join.rs) checks shared assignments across blocks. A compact key match still requires full verification. Rank projected onto the codeword separates changes of geometry from changes of decoded bits.
4. A conflict can direct [another measurement](../crates/qristal-vision/src/chart_atlas/remeasure.rs) to the affected addresses. A fitted model can prioritize this work. Acceptance still requires the codec's consistency, correction and parsing checks under the shared trial limits.
5. On selected spatially inconsistent reads, [edge registration](../crates/qristal-vision/src/chart_atlas/edge_fit.rs) uses the decoded pattern to predict transition directions. The new samples come from the exposure. A replacement must improve the optical fit and independently recover the same code within the call's budget. Both grids can be inspected in recovery mode.

A limited search may find one consistent payload while leaving other hypotheses open. [Identifiability](RECOVERY_CONTRACT.md#what-the-algebra-guarantees) applies to the specified system and observation assumptions. Finding a payload in a beam does not certify global uniqueness.

## Time, cancellation and successive frames

At 16 and 42 ms the nominal search windows are 14,667 and 39,000 µs. The rest allows time for final work and returning the result. A longer call can protect shorter admission windows in the queue. Deferred entries rejoin on extension. The frame shares one clock epoch, evaluation count, verification ledger and cancellation flag. Work admitted under a short window can continue beyond its boundary. Decisions inside that work can still depend on elapsed time.

A host that stages pixels can supply [FrameControl](../crates/qristal-vision/src/engine.rs) with the time already spent. For an admission window of length `W` and transfer cost `p`, the engine clock sees `max(0, W − p)`. The scheduler and the nested view comparison use the same origin. The remaining physical time already reflects that charge. Evaluation limits and verification allowances still come from the requested contract. Engine timings start at core entry. Measure the synchronous call separately for the cost of staging and reading back results.

For a protected short offer, the [scheduler](../crates/qristal-vision/src/scheduler.rs) and the [lattice portfolio](../crates/qristal-vision/src/engine/lattice/portfolio.rs) share the frame origin. During the first 39,000 µs the portfolio prices competing acquisitions and metric refits using at most the time left in this window. An active repair can continue on the frame clock. When that window expires, a new decision sees the actual remaining time. The initial 16 ms queue window alone does not bound the whole graph calculation.

An Adaptive request for an unscaled view may first take a compact sample. The reader builds the graph before deciding whether to hold time for the displaced view. The child window applies to the fit and verification only when the site buffer is full and more than a sixth of the edges conflict with the tree. A coherent graph keeps its normal allowance. See the [decision rule and scope](OBSERVATION_POLICY.md#time-for-competing-observations).

The [scan batch](../crates/qristal-vision/src/scan.rs) counts visited rows even when a finder search skips source rows. Linear stripes are at most 16 lines or about 8,192 pixels. High-order interpolation and diagonal checks use at most eight lines or about 2,048 pixels. One line is the smallest unit. A pose search checks each candidate triple. An interrupted alignment search publishes no partial winner.

Input conversion and graph construction also have cancellation points. An incomplete luma plane or histogram cannot become a new pyramid generation. For a tiled observation, the [HAL](../crates/qristal-hal/src/lib.rs) chooses the worker count once on the parent window. It sets aside a drain allowance for helpers and gives the work a child deadline on the same clock. Narrowing the group leaves more time to compute. A serial dispatch needs no helper allowance. The caller also works, and results retain input order. The allowance estimates join cost and gives no upper bound on OS scheduling delay.

The [surface path](../crates/qristal-vision/src/engine/surface.rs) checks remaining time during correction. Cancellation during a warp prevents the partial image from becoming a measurement. Worker completion, final verification, trace transfer and OS scheduling can still delay return. Measure elapsed time around the boundary that matters to your caller.

A continuation within a call retains its cursor and trial charges. Across exposures, [registration](../crates/qristal-vision/src/engine/temporal.rs) gates reuse. The engine measures the new image. Compatible [temporal constraints](../crates/qristal-codec/src/temporal.rs) can narrow the possible codewords after eliminating exposure-local unknowns. A stale optical score must never be relabeled as a fresh sample. The engine checks a previous lattice against the new exposure before allowing it to suppress a fresh periodic-grid probe. A failed registration and motion search releases the probe in the same call.

## Inspect a result

Use the [wire modes](INTEGRATION.md) to request actual samples and, where supported, a recovery record. QRS1 can hold the first winner's module centers and signed scores in logical order. QRT2 records optional operations in detector order, including unsuccessful work. Apply the transpose exactly once when joining those representations. An integrated or replaced sample can involve several pixels. A direct read may have no rectified raster.

The [field inspector](../apps/field-android/README.md) distinguishes observed coordinates, display guides and a later replay. Check for missing sections and truncated traces before inferring which decisions ran.

## Verification

Run `node formal/verify-formal.mjs` from the repository root. The [runner](../formal/verify-formal.mjs) pins the toolchain and checks the expected results of positive models, deliberate mutations and reachability probes.

| Scope | Checked in the standard run |
| --- | --- |
| [GICT](../formal/lean4/GictProofs.lean), [recovery](../formal/lean4/Recovery.lean), [graph face](../formal/lean4/GraphFace.lean), [observation order](../formal/lean4/ObservationOrder.lean), [spatial comparison](../formal/lean4/Spatial.lean) | 51 + 76 + 21 + 9 + 7 = 164 Lean theorems and an axiom audit |
| [Finite replay](../formal/lean4/FiniteReplay.lean) | 192 reference vectors |
| [TLA+ models](../formal/tla/) | Five TLC passes covering block equivalence, the unified kernel, chart certification, recovery protocol and frontier ownership |
| Controls | 20 expected counterexamples and 12 reachability checks |

The recovery proof splits newly read independent bit coordinates into ambiguity removed and additional consistency checks, assuming the parent system has a solution. It also gives the residual test for the measured values and an explicit inconsistent example with independent columns. A rank estimate alone cannot approve a read.

The order result assumes common deterministic transitions and an absorbing first success. The finite models bound the states they examine. Neither covers every numerical branch of the Rust engine, real sensor noise or Android scheduling. The [benchmark report](BENCHMARKS.md) tests those boundaries separately.
