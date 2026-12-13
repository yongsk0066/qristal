# How qristal 0.5.0 reads a frame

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

The [pyramid](../crates/qristal-vision/src/arena_pyramid.rs) reuses image storage across scales. Finder candidates may come from different resolutions, polarity or local crops. A triple supplies hypotheses for the top-left, top-right and bottom-left roles. Ring measurements help estimate pitch and version under perspective. Retaining several interpretations matters when a fold changes the apparent order of the corners.

The [scheduler](../crates/qristal-vision/src/scheduler.rs) selects both observations and geometry work. The rung names identify the computation being attempted. A call can skip rungs, interleave independent poses or return on the first verified read in single-symbol mode.

| Rung | Question | Evidence or operation |
| --- | --- | --- |
| R0 | Does the seed explain the symbol? | Probe the pose, finder rings and candidate QR sizes. |
| R1 | Can a single projective fit place the grid? | Alignment, projective sampling and rectification where needed. |
| R2 | Where does the plane bend or blur? | Fit a continuous landmark mesh, a hinge or an optical correction. |
| R3 | Can local phase or a cylindrical surface explain the residual? | Recover a displacement field and measure the resulting grid. |
| R4 | Which module does each measured site belong to? | Infer integer addresses, evaluate competing charts and query the codec for conflicting evidence. |

A conflict in a large region can justify R4 before an expensive R2 fit. The observation policy changes which views and address hypotheses receive time. Analytic is the default. Learned and Adaptive are explicit build and runtime choices. The [policy study](OBSERVATION_POLICY.md) gives the factors and training comparisons.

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

1. A direct sampler or rectified image supplies signed soft evidence for the module grid. Dark modules have negative scores. Known structure helps compare hypotheses. The codec checks format and version as applicable, removes the mask and deinterleaves bits into Reed–Solomon blocks.
2. [Block evidence](../crates/qristal-codec/src/block_evidence.rs) represents reliable bits, unknowns and permitted changes. In the binary image of a parity check $H$, unknown positions $U$ can explain a syndrome $s$ exactly when $s\in\operatorname{im}H_U$ for a fixed assignment with no other errors. A positive error allowance needs its own support search.
3. The [block solver](../crates/qristal-codec/src/binary_nullspace.rs) eliminates local unknowns. The [quotient join](../crates/qristal-codec/src/quotient_join.rs) checks shared assignments across blocks. A compact key match still requires full verification. Rank projected onto the codeword separates changes of geometry from changes of decoded bits.
4. A conflict can direct [another measurement](../crates/qristal-vision/src/chart_atlas/remeasure.rs) to the affected addresses. A fitted model can prioritize this work. Acceptance still requires the codec's consistency, correction and parsing checks under the shared trial limits.
5. On selected spatially inconsistent reads, [edge registration](../crates/qristal-vision/src/chart_atlas/edge_fit.rs) uses the decoded pattern to predict transition directions. The new samples come from the exposure. A replacement must improve the optical fit and independently recover the same code within the call's budget. Both grids can be inspected in recovery mode.

A limited search may find one consistent payload while leaving other hypotheses open. [Identifiability](RECOVERY_CONTRACT.md#what-the-algebra-guarantees) applies to the specified system and observation assumptions. Finding a payload in a beam does not certify global uniqueness.

## Time, cancellation and successive frames

At 16 and 42 ms the nominal search windows are 14,667 and 39,000 µs. The rest allows time for final work and returning the result. A longer call can protect shorter admission windows in the queue. Deferred entries rejoin on extension. The frame shares one clock epoch, evaluation count, verification ledger and cancellation flag. Work admitted under a short window can continue beyond its boundary. Decisions inside that work can still depend on elapsed time.

The [surface path](../crates/qristal-vision/src/engine/surface.rs) checks remaining time during correction. Cancellation during a warp prevents the partial image from becoming a measurement. Worker completion, final verification, trace transfer and OS scheduling can still delay return. Measure elapsed time around the boundary that matters to your caller.

A continuation within a call retains its cursor and trial charges. Across exposures, [registration](../crates/qristal-vision/src/engine/temporal.rs) gates reuse. The engine measures the new image. Compatible [temporal constraints](../crates/qristal-codec/src/temporal.rs) can narrow the possible codewords after eliminating exposure-local unknowns. A stale optical score must never be relabeled as a fresh sample.

## Inspect a result

Use the [wire modes](INTEGRATION.md) to request actual samples and, where supported, a recovery record. QRS1 can hold the first winner's module centers and signed scores in logical order. QRT2 records optional operations in detector order, including unsuccessful work. Apply the transpose exactly once when joining those representations. An integrated or replaced sample can involve several pixels. A direct read may have no rectified raster.

The [field inspector](../apps/field-android/README.md) distinguishes observed coordinates, display guides and a later replay. Check for missing sections and truncated traces before inferring which decisions ran.

## Verification

Run `node formal/verify-formal.mjs` from the repository root. The [runner](../formal/verify-formal.mjs) pins the toolchain and checks the expected results of positive models, deliberate mutations and reachability probes.

| Scope | Checked in the standard run |
| --- | --- |
| [GICT](../formal/lean4/GictProofs.lean), [recovery](../formal/lean4/Recovery.lean), [graph face](../formal/lean4/GraphFace.lean), [observation order](../formal/lean4/ObservationOrder.lean) | 51 + 71 + 21 + 9 = 152 Lean theorems and an axiom audit |
| [Finite replay](../formal/lean4/FiniteReplay.lean) | 192 reference vectors |
| [TLA+ models](../formal/tla/) | Five TLC passes covering block equivalence, the unified kernel, chart certification, recovery protocol and frontier ownership |
| Controls | 20 expected counterexamples and 12 reachability checks |

The order result assumes common deterministic transitions and an absorbing first success. The finite models bound the states they examine. Neither covers every numerical branch of the Rust engine, real sensor noise or Android scheduling. The [benchmark report](BENCHMARKS.md) tests those boundaries separately.
