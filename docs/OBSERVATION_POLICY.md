# Observation and address selection under a deadline

This note describes the observation policy in qristal 0.6.0. Earlier experiments explain the choice of inputs. See the [benchmark report](BENCHMARKS.md) for the current end-to-end results. The scanner has one verifier. Multiple measurements can propose the integer address of a corner. A learned weight cannot certify that address, a codeword or a payload. The first benchmark with this architecture is described below. The previous baseline is documented in [Lattice transfer](LATTICE_TRANSFER.md).

## What failed

At 42 ms the previous single-symbol engine missed Axis 22 L3 and L6 and typically missed Axis 25 L6 and L7. We separated image loss, bad geometry and queue starvation by intervening at different layers. The controls below use simulator geometry and are unavailable at inference.

| Observation | Axis 22 L3 | Axis 22 L6 | Axis 25 L6 | Axis 25 L7 |
|---|---:|---:|---:|---:|
| True matrix side | 33 | 33 | 29 | 29 |
| Errors with a single homography through the four true outer corners | 339 | 359 | 3 | 3 |
| Errors at projected module centers | 0 | 0 | 3 | 3 |
| Centers outside the image | 0 | 0 | 3 | 3 |
| Payload from the corner homography | miss | miss | exact | exact |
| Payload from true centers | exact | exact | exact | exact |
| Winning observation in both updated policies | refined lattice tree | refined lattice tree | finder ring projection | finder ring projection |

Errors count wrong module decisions on the entire grid, including structure. Retaining the three clipped positions in the denominator matters. In a development trace, the native grid at the coarse finder pose had 320 and 155 mismatches on the two folded images. Refitting the finder locations at native resolution before building the graph reduced these to 53 and 30. This is a change to graph evidence. Improving the optimization of a graph whose coordinate frame is already wrong is a different intervention. In the tilted cases the estimated side was often 33 even though the encoded side was 29. Three recognizable local rings still provided a strong constraint on the projection.

## State and observation model

A state comprises the remaining budget, plane, finder roles, observed image scales, graph and its address cursor, optical support on tested grids, the frame's verification ledger, and the continuation identity. The main entry points are [engine observations](../crates/qristal-vision/src/engine/observations.rs), [the R4 loop](../crates/qristal-vision/src/engine.rs), [view selection](../crates/qristal-vision/src/lattice_transport/observation.rs), and [address evaluation](../crates/qristal-vision/src/chart_atlas/proposals.rs).

1. Retain measured ring corners and compare polarity using confirmed quads. The sign of the fallback preference is the difference of the strongest supported raw and inverted observations. In a compressed or size-imbalanced triple with three quads and weak orientation margin, use the finder-local difference between the exterior and interior samples. These interior samples suggest an orientation. Their data values remain unknown.
2. Try a low-dimensional projective read where there is optical support. A camera-space center measurement has a direct map back to sensor pixels. A shifted phase hypothesis carries the corresponding permutation of source positions with the LLRs.
3. Allow a balanced, measured triple to compete for R4 after the first plane probe. Separate admission at native resolution from the enlargement ceiling. Competition is essential. Forcing the lattice ahead of every direct read during development cost both glare and moving-camera successes.
4. Measure complementary lattice views, test inexpensive address proposals, select a graph by observed support, then continue its canonical repair. The integer graph, capacities, pending flow and hit verification rules are independent of the selection prior.
5. An earlier frame may supply a continuation. Identity and stationarity tests determine what can be carried forward. Even for an unchanged graph, read the new gray plane. Do not carry successful byte decisions forward as a camera observation.

### Observing the geometry

A scalar projectivity along the common baseline has the form $f(t)=(at+b)/(ct+d)$. For two positions with nonzero derivatives on one finite branch,

$$
\left|\frac{f(t_2)-f(t_1)}{t_2-t_1}\right|
 = \sqrt{|f'(t_1)f'(t_2)|}.
$$

Both sides equal $|ad-bc|/|(ct_1+d)(ct_2+d)|$. The effective baseline scale is therefore the geometric mean of the endpoint scales. Replacing each derivative by the projected seven-module finder width gives the estimate $\widehat N=7+7\|b-a\|/\sqrt{w_aw_b}$. Finite widths, a baseline crossing a crease, localization error and diagonal pairs limit this approximation. [Two-ring reobservation](../crates/qristal-vision/src/geometry/rings/pair.rs) tests both adjacent roles and nearby valid versions. It estimates a projection from the two quads and refines signed edges. It then searches the missing ring and applies a correction proportional to $(v-3.5)/(N-7)$ in the local frame. The correction vanishes along the observed baseline. The verifier still samples the whole symbol.

[Three-ring fitting](../crates/qristal-vision/src/geometry/rings.rs) trims outlying corners, ranks nearby versions, and refits against edges at the 3, 5 and 7 module squares. For a measured edge line $l$ the point-to-line constraint is $l^T Hx=0$. It contributes one row, which avoids falsely treating an uncertain tangential coordinate as another measurement. The solve checks rank and the projected domain. A candidate can then be sampled directly or with an explicit phase step.

For two-tone axis-aligned symbols, [periodic sampling](../crates/qristal-vision/src/geometry/periodic.rs) estimates a pitch and phase by projecting gradient energy. Finder errors and timing rank alternative origins. The area observation integrates the central part of the predicted cell with clipped pixel weights. Its LLR and center are recorded under `periodic-area`. The point read has a different tag. For moving input several exposure hypotheses can tie on structure. The [exposure verifier](../crates/qristal-vision/src/chart_atlas.rs) tries bounded reads before spending rescue work on the leading candidates.

### Resolving the coordinate origin

On a connected component, changing every integer address by the same translation leaves all edge residuals unchanged. A local finder at TL, TR or BL contributes a known translation $t_r(N)$ equal to $(0,0),(N-7,0),(0,N-7)$, respectively. Its local projection $u_{ri}$ provides an integer vote for a component origin,

$$
o_{ri}(N)=\operatorname{round}(u_{ri})+t_r(N)-z_i.
$$

For a component seen by just one finder role, changing $N$ translates every vote together. A consensus statistic based only on vote differences cannot identify $N$ there. Two roles in a common component can break that symmetry. Additional shape or code constraints may still disambiguate an isolated component. This is the reason for [collecting local votes once and translating by role](../crates/qristal-vision/src/lattice_transport/origins.rs). The implementation checks the seed and valid side lengths up to three versions away, keeps the seed on equal support, and estimates new shifts for a changed address field. It never recomputes a new homography just to translate the local coordinates.

### Absolute anchors and relative edge observations

Let $B$ be the oriented incidence matrix, $d_e$ the measured integer jump, $x_i$ a real two-coordinate proposal and $q_i$ a finder-local target transformed into the component gauge. The two passes minimize quadratic objectives of the form

$$
\sum_e w_e \|(Bx)_e-d_e\|^2
+ \sum_{i\in A} \lambda_i\|x_i-q_i\|^2 .
$$

Their normal operator is $B^TWB+\operatorname{diag}(\lambda)$. For positive edge weights its quadratic form on a displacement is the sum of squared differences and the anchor penalty. Its kernel comprises exactly the translations on components without anchors. An anchor removes this translation freedom, even if the anchor itself is wrong. The latter is why the local DLT observations are soft and tested optically. The code accepts a local target only within the finder neighborhood, within 0.26 module of the nearest integer on both axes, and inside the proposed symbol.

The analytic reliability scales the original capacity by $(1-h)/(1+\delta)$, using the higher incident conflict rate and squared disagreement of the two local predictions. The optional depth-five tree predicts a replacement scale from thirteen graph measurements. Both are rounded and bounded by the original capacity. The second solve divides that initial weight by $\sqrt{0.25^2+\|e\|^2}$ using the two-dimensional residual from the first. The two diagonally preconditioned conjugate gradient passes each have a 48-step ceiling and budget checks. Neither approximate solve is a min-cut certificate.

A proposal can also interpolate a subset of the very same solution. After gauge removal let $\Delta_i$ be the largest distance to the rounded coordinate. If $\Delta_i\le0.31$, any further perturbation strictly below 0.19 in max norm preserves that rounding. This is a local rounding margin, unrelated to correctness of the integer label. The subset also requires agreeing incident capacity to exceed four times disagreeing capacity, equivalently more than 80% of the incident mass. It keeps the original component shifts and needs 24 usable sites. Re-solving an unrelated gauge here would confound interpolation quality with a change of origin.

## Which action should run next?

Let $h$ contain only evidence seen so far. For action $a$, $T_a$ is its elapsed time, $Y_a$ an exact read in a labelled evaluation and $O_a$ its new observations. A finite-horizon decision objective is

$$
V(h,b)=\max\left(0,\max_a
\mathbb E\left[
  \mathbf 1_{T_a\le b}\left(Y_a+(1-Y_a)V(h\oplus O_a,b-T_a)\right)
  -\rho\min(T_a,b)/B
  \mid h\right]\right).
$$

$B$ is the original allowance at the start of this decision and $b$ the remainder. A successful read terminates that trajectory. In the deployed scanner correctness is unknown, so the solver still needs the actual QR checks. The development replay uses the labelled first hit, a total time cost clipped once at $B$, and no online estimate of future ground truth. It is a small finite-policy approximation, not a solved Bellman equation.

Three consequences explain the policy.

* For a failed prefix $P$ the useful event for a new view is $Y_a=1$ **and** $T_P+T_a\le B$ on images where $P$ failed. High marginal recall alone can mean duplicating the first read.
* If two trials have fixed costs, do not change each other's state and both fit, their union of successes has the same probability in either order. The expected cost difference of $ab$ and $ba$ is $p_b t_a-p_a t_b$. This follows by paying for the second only on failure of the first. The larger $p/t$ should run first under those assumptions. No independence assumption on the two success indicators is needed. A deadline that admits only one trial, shared state, variable cost and correlated measurements given history all break the unconditional ratio rule.
* A second action that reproduces the identical measured graph, address field, sampler and evidence cannot expand a deterministic feasible set. Reusing the solved field for a different subset can. The implementation deduplicates rounded enlarged scales and equal address proposals within one graph. Native refitting, a new sensor frame or a different optical sample is a new observation.

The design relates to [cost-sensitive classifier trees](https://proceedings.mlr.press/v28/xu13.html). A greedy guarantee from [adaptive submodularity](https://arxiv.org/abs/1003.3967) would require hypotheses about diminishing marginal returns that we have not established. A better estimate of a finder role may make a previously useless address action much more valuable. No optimality or novelty claim is made here.


### Recorded trials and what can be learned from them

**Scope of the counts below.** The original scheduling study used 1,728 images from 960 parents. For the current Adaptive phase and transport fits, the input archive is `bench/training/transport_trials.json.gz`, with 4,224 exposures from 2,496 parents. The loader checks the decompressed digest and paired groups. Different decisions have different eligible subsets. Reproduce the active tables with `fit_decisions.py OUT --observation phase` and `fit_transport.py OUT` in the training directory.

The [replay archive and commands](../bench/training/README.md) contain 1,728 synthetic images from 960 roots. Every root has total weight one during fitting. There are 187 failures before a usable pose. The remaining 1,541 each have all five detector trials, including graph failures. The benchmark records bounded and full reads of the same proposals. It keeps their measured costs and whether the returned bytes matched. It does not multiply estimated probabilities.

We enumerated the 60 ordered triples of distinct views at 12, 22 and 34 ms of residual allowance. The fitting objective averages $\mathbf 1_{\text{exact within }B}-0.12\min(t/B,1)$ at 0.8, 1.0 and 1.2 times each allowance. This is an engineering preference for time, not an inferred device clock distribution. For a deployed prefix with the fitted proposal, paired replay gives the following raw counts.

| Residual allowance | First view | Added by second | Added by third | Total out of 1,728 | Available single-view successes missed by this policy | Parent-weighted recall |
|---|---:|---:|---:|---:|---:|---:|
| 12 ms | 740 | 9 | 0 | 749 | 163 | 42.12% |
| 22 ms | 841 | 46 | 5 | 892 | 111 | 52.01% |
| 34 ms | 855 | 75 | 16 | 946 | 66 | 55.28% |

On the subset with a pose, the weighted probability that at least one of the five isolated views succeeds within 34 ms is 64.6%. Substituting the product of the five marginal failure probabilities would predict 96.0%. Their failures largely coincide. The 66 remaining opportunities at 34 ms are a hindsight gap in this archive. They do not imply a causal policy can recover all 66. A failure without a pose cannot be recovered by ranking these five views.

### Baseline view order

The [baseline order](../crates/qristal-vision/src/lattice_transport/observation.rs) supplies a starting sequence. The [Adaptive policy](../crates/qristal-vision/src/lattice_transport/observation/decision.rs) can change this sequence. It selects a short sequence from the remaining allowance at entry, then checks affordability of each additional measurement against the current clock. It does not score all 60 permutations in a camera frame. The detector scales are quantized to eighths, capped by a twofold enlargement and a 600,000-pixel limit. An oversized region can be filtered down to half scale when at least eight pixels per module remain. Multiple proposals at the same physical scale share the coverage constraint. ROI site coordinates are mapped back to the original plane before optical verification.

* N uses the existing native pose. R refits the finder positions at full resolution.
* C, M and D aim for 11, 13 and 15 px/module during lattice observation.
* $s,m,l$ are sorted finder spans in pixels and $\bar f$ is their reported mean. Use the first matching row.

| Geometry | Below 17 ms | 17 to below 28 ms | At least 28 ms |
|---|---|---|---|
| $s<43,\ s<0.72m,\ m\ge0.88l$ | M C D | M D C | M D C |
| Other $s<43$ | C M D | C R M | C R M |
| $s<0.70l,\ \bar f<77$ | R C M | C R N | C R D |
| Remaining triples | R C M | R C D | R C D |

The small compressed case is a deliberate domain compromise. The synthetic-only optimizer preferred C first in this group. This lost previously recovered phone frames in development. Preserving M first and testing only the remaining sequence also gives a transfer warning. On failed first views at 34 ms, leaving out each template family in turn preferred M C N in every fold and changed the number of additional hits from 4 to 16 out of 75 eligible trials. At 22 ms it preferred M N D and changed 0 to 6 out of 47. The executable using those sequences lost the same isolated recapture twice, going from 190 to 189 of 190. Group B, frame 31 required the detail view at 28.6–28.9 ms. The fixed policy retains the detail opportunity. Those four captures are development evidence.

### Time for competing observations

A queue entry carries its admission horizon. Let $t$ be elapsed engine time, $r$ the remaining search time and $p$ input preparation in microseconds. The 42 ms reference horizon is $h=\max(0,39{,}000-p)$. While $t<h$ and the entry has a nonzero admission horizon at most $h$, the competitive price uses $u=\min(r,h-t)$. Otherwise $u=r$. The physical clock already includes preparation. The reference horizon uses the same origin, so the reader charges this cost once. Proposed metric refits and their retries use this competitive window. An already promised scale keeps priority. Every verification still draws on the shared ledger.

When a large footprint changes a first Native or Refined request to Compact, the reader remembers the original choice. Once the compact detector reports the 2,500-site limit, it may have dropped points in other regions. The reader checks the existing metric conflict test on the resulting graph. If more than one edge in six disagrees with the spanning tree, the fit and verification use a child deadline with $\max(p_{original},17{,}000-p_{Compact})$ µs held back. The current admission costs are 6,000 and 6,500 µs, respectively, so this leaves a nominal 10,500 µs for the displaced acquisition. The detector and graph have already consumed time when the reader makes this choice. If they overrun, the child can have no usable time. Applying the reservation on site count alone interrupted a successful read on a coherent graph during development.

After two acquisitions and at least two graph attempts, a speculative third view competes with the [retained repair](../crates/qristal-vision/src/engine/transport/frontier.rs). A completed, unsuccessful probe can supply an estimate only if it made a read, recorded support of at least 0.70 and had at most one conflicting edge in six on a nonempty graph. Only the owner of the repair slot sets this estimate. Replacing that graph invalidates its cost. A metric refit on shared sites does not measure a fresh acquisition.

Let $c$ be that probe's elapsed time and $a$ the new view's admission cost. If $u<3c+\max(a,c)$ the reader continues the retained graph before claiming the third view. The factor of three estimates address repair, surface fitting and the combined optical read and verification. The same rule applies to a new detector scale and to a change of anchors. An outstanding reservation or displaced first view takes precedence. The third view remains unobserved. A subsequent exposure needs a compatible registration and fresh optical measurements. There is no guarantee of reaching every unused view.

These rules constrain specific choices. CPU scheduling, the cost of the last indivisible step, evaluation limits and other decisions inside a probe can still change outcomes. The [action clock](OBSERVATION_DESIGN.md#replay-one-trace) tests a particular cost table. It cannot certify a deadline for arbitrary hardware.

### Baseline address order

* If at most one eighth of the edges disagree with the spanning tree, try its address field. A graph with no conflicts needs no competing relaxation. Keep the tree as the initial field for optimization even when its optical probe is skipped.
* If there are conflicts, try the calibrated field. The analytic anchor weight and radius are 160 and 4 modules. In the optional fitted variant the pair is (1200, 4) on M, (160, 4) on D, and (160, 6) otherwise. These are empirical parameters. An identical already sampled field on the same graph can be skipped.
* On the adaptive LLR grid compute $s_F=\sum_{i\in F}(1-2b_i)\ell_i/\sum_{i\in F}|\ell_i|$ on known function modules. Zero mass cannot unlock additional work. Exclude unknown data and format bits. On the probe path keep a bounded verification attempt, and require $s_F\ge0.70$ to consider expensive rescue or a supported subset. In the high-conflict fitted path a complementary analytic proposal additionally needs budget and evidence of at least 0.75. These gates rank spending. They do not establish truth, an optimal integer label or uniqueness.
* The [frontier](../crates/qristal-vision/src/engine/transport/frontier.rs) keeps paused probes and a separate choice for deeper repair. The canonical graph-TV, seam, CHART, GICT and phase solvers remain available subject to time and evidence. Losing the clock or a beam slot can never certify the absence of another valid codeword.

The archive has 38,179 matched reads with usable sites. In the rows below the bounded read failed. Costs are the difference between the two measured alternatives, with no independence assumption across rows. These observations are conditional frequencies within an instrumented training experiment.

| Fixed-pattern agreement | Additional hits | Bounded failures | Mean additional µs |
|---|---:|---:|---:|
| below 0.50 | 0 | 14,347 | 3,401 |
| 0.50 to below 0.65 | 6 | 1,662 | 2,806 |
| 0.65 to below 0.70 | 17 | 670 | 2,430 |
| 0.70 to below 0.75 | 48 | 764 | 2,377 |
| 0.75 to below 0.85 | 301 | 2,139 | 1,968 |
| 0.85 to below 0.92 | 491 | 2,058 | 1,531 |
| 0.92 to below 0.98 | 371 | 1,281 | 1,185 |
| 0.98 or above | 39 | 101 | 807 |

The 0.70 rule gives up 23 observed rescue opportunities below that threshold in exchange for time elsewhere. On the same 34 ms replay the deployed thresholds reached 946 rows. Always expanding reached 940, never expanding 901, disabling subset reads 927 and always reading the tree first 934. Analytic addresses alone reached 948. A simple switch to analytic on large finders looked attractive in the recording but reduced a development engine run from 83 to 81 on 96 and from 159 to 156 on 192. The frame-level verifier shares costs and state. Isolated counterfactual values cannot simply be substituted for whole-engine results.

## Dataset integrity and model scope

We refitted the existing edge prior byte for byte. A depth-five tree estimates relative reliability on matched edges and a bounded leaf adjustment uses signed-cut deficits. It has no camera or payload identifier. Only training graphs are eligible. The [refit checks](../bench/training/lattice_data.py) cover the scene table, unique parameters and seeds, all reference corners, vertex and edge pairs, and optional original pixels. A separate [split audit](../bench/training/audit_splits.py) checks canonical PGM and raw payload fingerprints. The concern is leakage through shared roots or test-driven choices, as discussed by [Kapoor and Narayanan](https://arxiv.org/abs/2207.07048).

* Of 288 original M-level images, 22 lacked a usable graph. Nine more failed the fit selection. The resulting 257 graphs contain 1,685,968 matched edges with 80,750 disagreements, plus 3,774 signed cuts. At most one unit of total sample weight comes from each graph. Different endpoint matching tolerances changed the observed disagreement prevalence from 4.79% to 3.81% in a sensitivity analysis. These are conditional labels, not independently sampled errors.
* Holding out each of six template families and refitting the tree and leaf weights improved the per-scene average precision of error ranking in all six folds. Macro AP was 0.622 analytic and 0.744 fitted over 249 scenes containing errors. The remaining eight error-free graphs do not define this ranking metric. The fitted edge score is not calibrated as a payload probability.
* Historical split-local basenames are reused. For example all 96 names in the development set also appear in the edge fit. No exact PGM or raw payload was shared across the independent sets audited here. Re-rendered siblings were grouped explicitly. No exact overlap does not imply distributional independence. Original simulations tie resolution to mask and replicate, use a limited pose distribution and a structured text prefix. The AP and the schedule folds share a simulator family with training.
* The historical 96, 192, additional Q 96, original 28, phone replays and first ruled 384 have been examined. They are development or regression evidence. The new factorial 512 and second ruled 384 were reserved before measuring the final policies. Their results did not change the runtime policy. For the external sources the earlier aggregate was visible, with only part of each source used for detailed development. Remaining clusters are a conditional comparison.

### What the extra model changes

There are three differences between the default analytic and the opt-in fitted policy. The first is the estimator of *edge reliability*. The second is the strength and radius of the *finder anchors*. The third is whether a high-conflict graph can get a second analytic proposal. A trace called `lattice-refined-tree` reflects the spanning tree of the measured graph. A learned decision tree is never needed to read that proposal. A winning `lattice-learned-*` tag identifies a particular proposal, but cannot establish whether a different method would have succeeded.

The offline [first-address intervention](../bench/training/analyze_address.py) holds the observation sequence fixed. With an entry pose, we condition on a first graph with conflicts and positive time remaining after acquisition. Alternative orders spend the *measured* cost of each selected solve and read. An early exit still incurs the cost of acquiring the graph. The unchanged later views are charged only if reached. The numbers include successes at later views on the same image. They bound the usefulness of a preferred order in the replay only.

| Residual time at entry | Eligible | Abandon graph | Tree only | Analytic only | Fitted only | Reference | Cross-fitted order | Hindsight |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 ms | 1,356 | 340 | 601 | 741 | 724 | 738 | 739 | 783 |
| 22 ms | 1,522 | 692 | 755 | 885 | 872 | 880 | 871 | 922 |
| 34 ms | 1,525 | 808 | 852 | 939 | 927 | 934 | 938 | 961 |

The cross-fitted decision uses only residual time, edge count and conflict fraction. As in the continuation study, the model can select one split or a constant on five training families and is evaluated on the sixth. The held-out order gained 12 and lost 11 at 12 ms, gained 10 and lost 19 at 22 ms, and gained 17 and lost 13 at 34 ms. This single split is not enabled in the engine. At 34 ms, among 836 graphs with more than one eighth of edges in conflict, the tree-only choice achieved 302 and the analytic choice 379. In the other 689 graphs these counts were 550 and 560. The stronger opportunity is on conflicted graphs. This difference is conditional on the measurement process and the fixed suffix.

### Region loss and quantization

For one coordinate let $r=Bx^*-d$ and $u=B\mathbf1_S$ for a tested region. Changing this region by one cell changes the absolute residual by $g_e=|r_e\pm u_e|-|r_e|$. On boundary edges with integer residuals this is either $+1$ or $-1$. For positive weights $v_e$, $W=\sum_{\partial S}v_e$, and $D=\sum_e g_e v_e$, the signed margin is

$$m=D/W=1-2W_-/W,$$

where $W_-$ is the weight of edges improved by the *incorrect* move. When all boundary edges improve, every positive weighting gives $m=-1$. Changing a positive scalar per edge cannot repair that cut. This statement concerns the measured, matched subgraph and its relative constraints only. Absolute anchors, missing edges, better signed displacement observations and extra vertices can all change the conclusion.

Let $\hat v_e$ be the actual weight after ties-to-even rounding and clamping, and $\eta=\sum_{\partial S}|\hat v_e-v_e|$. Then $\hat D\ge D-\eta$ and $\hat W\le W+\eta$, so $D>\eta$ implies $\hat m\ge(D-\eta)/(W+\eta)>0$. This is sufficient and can be loose. It does not cover the second residual-dependent solve. A nonpositive margin on a sampled cut prevents strict uniqueness for that unanchored objective. Positive margins on just the sampled cuts do not imply global uniqueness.

For each sampled cut let $a,b$ collect signed gain and unsigned mass by classifier leaf and let $c$ be the vector of leaf scales. For fixed $\gamma$ the half-space $(a-\gamma b)^Tc\ge0$ is equivalent to $m\ge\gamma$ if $b^Tc>0$. For any independent box $l\le c\le u$ the maximum possible surplus on this single cut is $\sum_i q_i(u_i\mathbf1_{q_i>0}+l_i\mathbf1_{q_i\le0})$ for $q=a-\gamma b$. A strictly negative maximum proves this restriction impossible even before combining the other cuts. Positive maxima can require mutually incompatible scales. The [diagnostic](../bench/training/quantized_margins.py) also solves a linear feasibility problem and a strongly convex control with the original leaf box, $\gamma=0.25$ and the same penalty coefficient 10. Its squared hinge deficits have a fixed denominator $b^Tc^0$ from the pure classifier. The current fitted prior uses $b^Tc$ instead.

Each row below holds out one whole template family at a time and combines the out-of-fold observations. The shared 3,774 signed boundaries are selected from threshold sets of the tree address errors in 257 graphs. Each uses at least four matched edges. The analytic comparison reconstructs features from archived float32 values. Runtime analytic calculations retain higher precision. For fitted priors we round leaf values to the emitted eight decimal places before quantizing.

| Edge scale | Macro AP | Positive before rounding | Positive guaranteed by bound | Positive after rounding | Sign changes incl. ties | Rounded margins ≥ 0.25 |
|---|---:|---:|---:|---:|---:|---:|
| Original capacity | .0480 | 2,944 | 2,944 | 2,944 | 0 | 2,550 |
| Analytic | .6218 | 2,754 | 2,546 | 2,757 | 45 | 2,461 |
| Fitted classifier | .7751 | 3,070 | 3,008 | 3,066 | 18 | 2,778 |
| Fitted classifier with current region loss | .7443 | 3,088 | 3,048 | 3,081 | 21 | 2,808 |
| Fitted classifier with fixed mass | .7638 | 3,088 | 3,011 | 3,083 | 28 | 2,804 |

The region stage gained 24 positive boundaries and lost nine relative to classification alone. Its AP was lower. On the full training fit the 26 leaves each contained observations from at least 91 scenes. The box feasibility check failed at 0.25 in all six training folds and on all training data. No model weights were changed by the diagnostic. The training archive, overlap checks and model comparisons can be replayed with the [training scripts](../bench/training/README.md).

The full tree's box gives 561 cuts with strictly negative best signed gain even at zero target and 822 cuts individually unable to meet 0.25 (numerical tolerance $10^{-10}$). More strongly, **62 signed cuts across 40 matched graphs** reduce the objective on *every* boundary edge. This last test uses integer residuals, independent of the classifier, training convergence, quantization, and the choice of any positive edge capacities. Their location uses ground truth and is unavailable at inference. Treat these as a motive for gathering complementary anchors or changing the observed jumps. These counts do not predict 40 payload failures.

## Engineering the time budget

A configured single-symbol deadline at or below 42 ms reserves $\min(B/12,3\,\text{ms})$ once. At 42 ms the internal search allowance is therefore 39 ms. The measured endpoint remains 42,000 µs. A competing planar probe with another lattice task waiting and more than 8 ms left uses a scoped allowance of $\min(6\,\text{ms},b-6\,\text{ms})$. The deadline guard shares the parent ledger, cancellation and evaluation counter. It is restored on return. Bounded-only subpixel trials preserve a direct rectified read. An earlier experiment that simply capped all initial work at 4 ms lost all seven glare cases.

A memory pass over the whole frame is also work. The finder detectors share run-based connected components with different dark and white connectivity. The pose pipeline checks the padded FFT size before deblurring, and rejects expensive rasters using a price for both interpolation and module calibration. The estimates are admission heuristics, not upper bounds for every device. Critical inner loops check cancellation and time. Interrupted construction cannot publish an incomplete address graph.

In a diagnostic run, a spurious high version spent 13.9 ms on interpolation, then entered calibration with 2.8 ms left internally. The old fitter rechecked the same fixed QR positions for each PSF parameter. The new fitter traverses the fixed modules once and accumulates the eight costs in parallel, preserving row-major accumulation order within each sum. Alignment-square lookups reject distant rows before scanning columns. A differential test across V1–40, three input families, both raw and dealiased sampling, and every reserved and fixed bit produced byte-identical data. The troublesome tilt frame exceeded 42 ms on 55/80 executions before this last change and 0/80 after it. This is a repeated timing diagnostic on one negative outcome.

## Reproduction and interpretation

Use the [training commands](../bench/training/README.md) for isolated replay. The `lattice_transfer` example below compares Analytic with Learned. To evaluate Adaptive use the [benchmark commands](BENCHMARKS.md#reproduce-the-public-runs). Generate independent fixtures with the following commands from the repository root. Each output path must be new. Neither generator passes its control table to a timed scanner.

~~~sh
cargo run --offline --release --manifest-path bench/Cargo.toml -p qristal-bench --example developable_holdout -- ruled 96 96
cargo run --offline --release --manifest-path bench/Cargo.toml -p qristal-bench --example random_folds -- random-folds
cargo run --offline --release --manifest-path bench/Cargo.toml -p qristal-bench --features learned-lattice --example lattice_transfer -- --fixtures ruled > ruled-results.tsv
cargo run --offline --release --manifest-path bench/Cargo.toml -p qristal-bench --features learned-lattice --example lattice_transfer -- --fixtures random-folds > fold-results.tsv
cargo test --offline --release --manifest-path bench/Cargo.toml -p qristal-bench --features learned-lattice --test observation
~~~

The [ruled camera](../bench/crates/qristal-bench/examples/developable_holdout.rs) independently intersects rays with strips, integrates pixels and models exposure. It covers tilt, crease, smooth bend and accordion folds. It shares the encoder. The [factorial challenge](../bench/crates/qristal-bench/examples/random_folds.rs) draws fold lines without Axis 22 pose templates. It crosses V2–7, V9 and V12 with all eight masks and all four error correction levels, with one two-fold and one three- or four-fold case per configuration. It uses twelve random payload bytes and a separate geometry and noise stream within qristal-sim. Its optics are still related to training. The two sets cannot replace independent physical captures.
