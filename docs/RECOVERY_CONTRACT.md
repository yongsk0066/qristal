# Recovery under a time budget

qristal 0.5.0 separates the evidence for a decoded payload from the evidence for its geometry. Read this with the [observation study](OBSERVATION_POLICY.md) and [engine architecture](ARCHITECTURE.md).

## Choose one engine policy

| Engine policy | Proposal mechanism | Build |
|---|---|---|
| Analytic | Local frame disagreement and conflicts | Default Rust build |
| Learned | Fitted edge reliability and the associated proposal policy | `learned-lattice` in Vision |
| Adaptive | Joint jump alternatives and conditional choices of view, address and remeasurement | `learned-lattice` in Vision, select `Adaptive` |

The [release benchmarks](BENCHMARKS.md) exercise Adaptive. This policy retains the fitted choices in [trained_decisions](../crates/qristal-vision/src/lattice_transport/observation/trained_decisions.rs) and [trained_transport](../crates/qristal-vision/src/lattice_transport/observation/trained_transport.rs). Neither latent model scores nor the fraction of successful training continuations are evidence for the correctness of a decoded string. A policy comparison changes several decisions at once. To attribute an effect to one tree, intervene on that decision at the same observed state, with the same accounting for trials, time and previously supplied bits.

On Android build the AAR with `-PqristalLearnedLattice=true`. Select `ObservationPolicy.ADAPTIVE` on the engine, or `-Pobservation=ADAPTIVE` in the field application. An analytic comparison uses `ObservationPolicy.ANALYTIC` with the same binary. A trail of observed decisions and samples is available through `DecodeOptions(deadlineMs = 42, maxSymbols = 1, withRecovery = true)`. The general Android default deadline is different. Check [the binding](../packages/android/src/main/kotlin/dev/qristal/android/QristalTypes.kt) for limits and mode precedence.

For native and Wasm benchmarks opt in to `adaptive-lattice` on the benchmark and Wasm targets. Keep the runtime option `--adaptive-lattice` consistent with the selected feature. Compare `observation-policy` in the native executable with the web engine's `observationPolicy`. Check both fields in the Arena result. An old checked-in web binary may embody a different policy.

## Which samples belong to a result?

The first winning symbol owns the sampled array. Where available, module `i = row * qrSize + column` has score `softLlr[i]` and unrotated input coordinates `moduleCenters[2*i]` and `moduleCenters[2*i+1]`. Negative scores indicate dark modules. Zero can mark a missing or ambiguous observation. The arrays already include any winning transpose. A direct sampler may never create a rectified raster.

The [Android QRT2 reader](../packages/android/src/main/kotlin/dev/qristal/android/RecoveryTrace.kt) exposes optional records in detector order. For a detector-order grid use `inputIndex(i, transposed)` to locate the cell corresponding to logical index `i`. For a combined observation, one center can describe a reference position while taps, replacements or older frames contribute to the score. See the recorded support before interpreting an individual score as a single pixel. A missing section supplies no measurement. A later offline replay has its own state, trace and result.

A decoded payload can survive large position errors. [Edge registration](../crates/qristal-vision/src/chart_atlas/edge_fit.rs) can use the decoded pattern to locate nearby transitions in the source image and request a second measurement. Report the original and accepted grids separately. Agreement between reads constrains the payload. Physical position still requires independent reference coordinates.

## What constitutes progress

1. The detector proposes a pose and a physical scale. The same sites may support multiple metrics. [Coverage](../crates/qristal-vision/src/lattice_transport/observation/coverage.rs) concerns measured scales. A claim on a scale is different from a completed read of every possible address at that scale.
2. A lattice observation yields signed relative edge differences and an absolute origin hypothesis. Preserve the seed, its physical correspondence and the alternative derived from the new relative addresses. A common coordinate change acts on both the local coordinates and the origin map. [Address identity](../crates/qristal-vision/src/lattice_transport/address.rs) is checked on the resulting physical assignment.
3. [The graph frontier](../crates/qristal-vision/src/engine/transport/frontier.rs) owns paused probes, the active cursor and a bounded choice of completed probes for deeper repair. A new partial attempt cannot replace a previously staged registered graph merely by finishing later. A verified grid can supersede it. Within a frame, an extension keeps its original evidence and accounting. Changing the exposure requires registration and new samples.
4. [The chart solver](../crates/qristal-vision/src/chart_atlas/joint.rs) constructs a tangent for a fixed incidence relation. With the local robust weights frozen, write the whitened residual model as $r-Q a-D u$ with $Q^TQ=I$. For the penalty $\lambda\|a\|^2+u^TLu$, eliminating $a$ yields

   $$S=D^T[I-QQ^T/(1+\lambda)]D+L.$$

   Using the orthogonal complement basis and retaining the old independent prior changes the problem. The shifted parameter $a'=a+Q^TDu$ must carry the cost $\lambda\|a'-Q^TDu\|^2$. [Profile elimination](../crates/qristal-vision/src/surface_field/profile.rs) applies the operator without constructing an image-sized dense projector. [Phase coupling](../crates/qristal-vision/src/surface_field/coupled.rs) converts displacement to module units. These are local models at one linearization.
5. Evidence goes through the ordinary layout, mask, deinterleaving, bit quotient and block validation. [Targeted remeasurement](../crates/qristal-vision/src/chart_atlas/remeasure.rs) follows a suspect observation back to its optical support. It must read actual sensor values. An algebraic witness alone cannot justify changing a measured sign.
6. [Track constraints](../crates/qristal-codec/src/temporal.rs) combine compatible partial observations. The general [binary affine operation](../crates/qristal-codec/src/temporal/affine.rs) eliminates variables local to one exposure. With independent unknown signs the fast path can simply drop those rows. A bias shared across frames must remain in the common space. The vision layer owns [registration, validity and history](../crates/qristal-vision/src/engine/temporal.rs).

## What the algebra guarantees

**Integer addresses.** For edge residual $r=z_j-z_i-d$, weight $w$ and a feasible, divergence-free signed dual $f$ with zero gap, a correction $h$ has excess energy

$$\sum_e\left((w-f)[r+h_j-h_i]_+ + (w+f)[-r+h_i-h_j]_+\right).$$

Each coefficient is nonnegative. Each positive coefficient therefore imposes a directed difference bound for staying at the optimum. Mutual reachability along zero-length bounds fixes the relative correction. This conclusion is conditional on the frozen graph, both the objective and the dual certificate. A wrong jump or assignment can be rigid for that objective. Inspect [the face computation](../crates/qristal-vision/src/lattice_transport/optimal_face.rs) and [GraphFace](../formal/lean4/GraphFace.lean).

**Fault-aware assignment.** For a fixed block let $s$ be its syndrome and let $E$ contain the binary columns of erased bits. For allowed symbols $T$ let $J_T$ contain the columns affected by the error. Feasibility means

$$s\in \operatorname{im} E + \operatorname{im} J_T.$$

At positive radius, a mismatch on the strict zero-error key cannot exclude all supports. A projected key collision requires a full check of the same assignment in each block. [The sieve](../crates/qristal-codec/src/quotient_join/sieve.rs), [support search](../crates/qristal-codec/src/quotient_join/fault.rs) and [verification](../crates/qristal-codec/src/quotient_join.rs) separate feasible assignments from returned payloads. Limits on work, formats or retained candidates invalidate a global absence claim.

**Identifiable information.** For a consistent fixed binary system $Ax=b$ and code map $F$, the possible codewords have dimension

$$d_F(A)=\operatorname{rank}\begin{bmatrix}A\\ F\end{bmatrix}-\operatorname{rank} A.$$

An added observation $L$ reduces this dimension by $d_F(A)-d_F(\begin{bmatrix}A\\ L\end{bmatrix})$. A geometric degree of freedom invisible to $F$ need not be resolved. Complementary rows can have zero individual gain and positive joint gain. The [rank calculation](../crates/qristal-codec/src/observability.rs) applies within a branch. Payload agreement also requires validating parsing, and a union over all relevant feasible branches. Exact inference on selected branches gives no coverage guarantee for discarded branches.

## Reproducing and interpreting measurements

Use identical ordered bytes, scene identity and generation of the initial engine. A cold experiment creates a fresh engine per independent image. A stream may carry a compatible cursor. A live camera creates new exposures. In each case grade exact payload bytes, wrong returns, negative alerts and deadline overruns separately. Include all misses. For first acquisition report how many presentations ever returned a result. Use a separate denominator for repeated calls after acquisition.

[Gray8 receipts](../bench/crates/qristal-bench/src/bin/gray8_receipts.rs) support keyed inputs and a diagnostic action clock. `QRISTAL_DECISIONS=1` records observations and ownership. `QRISTAL_DISPATCH=1` adds worker detail. Keep logs with their source TSV. Run `python3 bench/validate_receipts.py run.tsv` against the corresponding `run.log` before interpreting a trajectory. Missing, omitted or truncated records limit conclusions about continuity. The deterministic clock tests the chosen costs. It cannot predict device scheduling delays.

The [formal runner](../formal/verify-formal.mjs) checks Lean lemmas, finite reference cases, bounded state machines and deliberately broken variants. `node formal/verify-formal.mjs --full` requests the extended block model. [ObservationOrder](../formal/lean4/ObservationOrder.lean) concerns common ordered stages and an absorbing first success. [LatticeFrontier](../formal/tla/LatticeFrontier.tla) checks ownership in a finite abstraction. The deployed scheduler still has time-dependent interior choices. Neither check proves a hard real-time bound, a global optimum, or monotone recognition across independent runs on a thermally limited phone.
