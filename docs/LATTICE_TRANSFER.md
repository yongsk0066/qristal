# Lattice recovery under a 42 ms budget

This report describes the earlier comparison. See [the current observation policy](OBSERVATION_POLICY.md) for the subsequent solver, evaluation splits and latency measurements.

The question is whether a local reliability estimate improves the *next grid we verify*. The answer depends on which resolution reaches the solver, which integer differences are wrong together, and how much time remains for optical verification. A local edge classifier has no authority over payload acceptance.

## Why the L7 pilot regressed

A depth-four tree trained on repeated observations of one recaptured L7 symbol replaced the weights used by the original graph. In the pilot two-policy comparison on 96 new multi-fold cases the counts changed from 33 to 32 and 32 to 31. A separate three-policy comparison recorded 33 to 33 and 31 to 30. Two experiments separated the failure modes.

* In a separately instrumented 42 ms baseline, 33/96 decoded. Of 63 misses, 36 never produced a lattice. With the offline budget (650 ms), 24 of those 36 decoded with the first rough tree. The early R4 job used the upper limit for upsampling as an admission condition for the lattice itself. A large, well resolved symbol could spend its whole budget on earlier planar fits.
* At 650 ms the original weights decoded 82/96 and the L7 weights decoded 81/96. Three gains concealed four losses. All four were previously verified by `chart-rank1-atlas`. On `v2-m7-2` both paths initially observed 479 sites, 3,864 edges and 1,076 tree conflicts. Both integer solves reported a dual witness, yet changed capacities changed the solution and the fit. Of 307 edges given more than 0.5 error probability by the L7 tree, 60 agreed with the simulator on the matched subset. A valid dual witness applies to its own objective. It does not validate that objective against the camera.

The offline and instrumented runs establish a mechanism. The timed comparison below uses separate release runs without the diagnostic hooks.

## One scheduler, one verifier

The policy is fixed on engine construction. `VisionEngine::new()` selects `Analytic`. `VisionEngine::with_lattice_policy(LatticePolicy::Learned)` requires the `qristal-vision/learned-lattice` feature. The FFI feature of the same name selects that policy at construction. The default build excludes the trained module. No inference runtime is linked.

| Policy | Early lattice scheduling | Address proposals before remeasurement |
|---|---|---|
| `Legacy` | Previous detail gate | Tree, canonical relaxation |
| `Native` | Also admit resolved native observations | Tree, canonical relaxation |
| `Analytic` | Same as Native | Tree, analytic relaxation, canonical relaxation |
| `Learned` | Same as Native | Tree, fitted relaxation, canonical relaxation |

The coarse route still needs a finder-size ratio at most 0.80 or bend evidence, and pitch at least 2.6 px/module. A single-symbol triple outside the detail gate can now compete at native resolution. Strong directional gradients (existing anisotropy threshold 1.55) retain planar priority on this new route. This guard addresses collisions with tilted, motion-blurred planes.

A detail job with at least 43 pixels across its smallest finder (seven modules at six pixels with one pixel of slack) can try the native tree before enlargement. It requires 24 ms of estimated headroom and a fresh entry or pose checkpoint. A failed probe cannot seed the enlarged graph with its addresses or its pixels. These are empirical scheduling rules.

`ChartProgress` keeps the calibrated relaxation separate from the canonical one. The two-pass iteratively reweighted least-squares solver uses the same base prior in both passes. The second pass divides by $\sqrt{0.25^2+\|r_e\|_2^2}$. Equal address arrays can skip duplicate reads in the same exposure. On resume the decoder samples the new exposure. Canonical Graph-TV capacities, the pending integer flow, CHART and the codec's verification rules remain independent of the fitted weights. An extra proposal takes time and can displace a later success.

Winning channels `lattice-native-tree`, `lattice-analytic`, `lattice-learned` and `lattice-relaxed` identify the actual successful proposal. An enabled model can be bypassed entirely. On the first learned run of the original 96, 45 of 76 wins came from the rough tree, 19 from the native probe, nine from the fitted proposal and three from other routes. A winning channel alone cannot establish a counterfactual gain.

## What to learn

For an oriented graph let $(Bx)_e=x_j-x_i$ and let $y_e$ be the observed integer jump in one axis. Fix a reference address $x^*$ and residual $r=Bx^*-y$. Under positive weights $v$ the scalar graph total variation objective is

$$
 E_v(x)=\sum_e v_e\left|(Bx)_e-y_e\right|.
$$

For a set of vertices $S$, let $\delta=B\mathbf{1}_S$. The signed unit step $\sigma\in\{-1,1\}$ has cost increment $D_e^\sigma=|r_e+\sigma\delta_e|-|r_e|$. Use the normalized signed gap

$$
 m(S,\sigma;v)=
 \frac{\sum_e v_e D_e^\sigma}{\sum_e v_e|\delta_e|}.
$$

The numerator equals $E_v(x^*+\sigma\mathbf{1}_S)-E_v(x^*)$. The denominator is cut mass. The gap belongs to $[-1,1]$ by the triangle inequality and is invariant to uniform positive rescaling. Uniform shrinkage cannot erase a negative gap.

**Sufficient and necessary test on a complete fixed graph.** On a connected observation graph with integer labels, known $x^*$ and no other constraints, $x^*$ is the unique minimizer up to translation if and only if every nontrivial signed unit cut has strictly positive gap. For disconnected graphs apply the claim per component.

* Necessity follows by trying the unit shift itself.
* For sufficiency subtract a constant from any integer perturbation $h$ so $\min h=0$. Write $h=\sum_{k=0}^{\max h-1}\mathbf{1}_{h>k}$. On a given edge all nonzero increments have the same sign. Convexity of $|r+t|$ bounds the total cost increase below by the sum of the separate first-step increases. Thus if the minimum gap is $\gamma>0$, then $E_v(x^*+h)-E_v(x^*)\ge\gamma\sum_e v_e|(Bh)_e|>0$ for a nonconstant $h$.

This argument applies to a fixed scalar integer objective on each axis. The scanner lacks reference addresses. The training masks cover only matched edges, and the floating solver couples the axes. The statement gives a training objective, with no optimality claim for a proposed grid, a QR decode, or the sampled cut set.

### From edges to region shifts

Let $w$ be canonical confidence, $J_i$ the normalized local frame at site $i$, and $q_e$ the larger conflict fraction of the two endpoints relative to the spanning tree. The analytic multiplier is

$$
 c^{\rm geom}_e=\frac{1-q_e}{1+\|(J_i-J_j)y_e\|_2^2}.
$$

Here $y_e$ is the two-coordinate step. The learned variant uses a depth-five decision tree with a minimum of 500 samples per leaf. Its 13 input features use jump, frame, incidence and tree consistency information. Each usable scene contributes unit total mass to the edge classification step. There are no identifiers, payload bytes, masks, simulator coordinates or previous decode results in the inference features.

Let $\ell(e)$ be the selected leaf, $c_\ell^0=1-\widehat{P}_\ell(\text{wrong jump})$, and $v_e=w_ec_{\ell(e)}$. For each axis use the level sets of $x^{\rm tree}-x^*$, skip boundaries with fewer than four matched edges and include both signs. With this finite set $\mathcal D$ optimize

$$
 \tfrac12\|c-c^0\|_2^2+
 \frac{10}{|\mathcal D|}\sum_{(S,\sigma)\in\mathcal D}
 [0.25-m(S,\sigma;v)]_+^2,\qquad
 c_\ell\in[0.025,1]\cap[c_\ell^0-0.12,c_\ell^0+0.12].
$$

The fitting script groups boundary differences and masses by leaf. For a deficit $d=[a^\top c]_+/(b^\top c)$ the active gradient of its square is $2d(a-db)/(b^\top c)$. L-BFGS-B finds a bounded local fit. At inference the multiplier is applied once as $\operatorname{clamp}_{[1,w_e]}(\operatorname{roundEven}(w_ec_e))$ before the two passes. The fitted value after this optimization is a proposal multiplier, without a probability calibration guarantee.

Of 1,364 signed partial cuts on 90 matched diagnostic graphs from the original 96, non-positive gaps occurred 335 times with canonical weights, 407 with analytic weights, 287 with the tree prior and 279 after fitting. The corresponding mean squared margin deficits were 0.14858, 0.18350, 0.14384 and 0.14019. Edge average precision fell from 0.7848 to 0.7367 between the last two variants. These diagnostics use 462,314 eligible edges and quantized proposal weights for the gaps. Neither metric substitutes for timed exact payload recovery.

## Inputs and replay

`bench/crates/qristal-bench/examples/lattice_transfer.rs` fixes the rendering parameters. All cohorts use every mask and the same simulator family. Seeds, payloads and variable geometry differ. Template indices are zero based.

| Cohort | Seed | Versions | Templates | EC | Frames |
|---|---:|---|---|---|---:|
| train | 93373521 | 2–7 | 1–6 | M | 288 |
| inspect | 47263013 | 2,3,4,6 | 2,5,6 | M | 96 |
| holdout | 33587429 | 2–7 | 2,4,5,6 | M | 192 |
| blind | 80852613 | 2,4,5,7 | 1,3,6 | Q | 96 |

Only `train` was used to fit the model. The first 96 and 192 served as development comparisons. The additional Q cohort was rendered for a separate check after the scheduling changes. These splits test payload, mask, pose and error-correction transfer within a simulator. They share fold families. The Galaxy S25 Ultra replays contain repeated frames and a repeated L7 payload. Device generalization needs new captures.

```sh
cargo run --offline --release --manifest-path bench/Cargo.toml -p qristal-bench \
  --features learned-lattice --example lattice_transfer -- inspect > inspect.tsv
```

Repeat with `holdout` or `blind`. The example renders pixels, runs both policy orders and prints per-frame outcomes. The reported measurements used pre-rendered Gray8 buffers, one release binary, the same policies, single symbol, 36 hypothesis cap, `WinningTraceSink` and `decode_with_pool_trace_and_abort`. The wall interval excludes engine construction, loading, camera, JNI and display. One exact byte payload returned within 42,000 microseconds is a hit. Time includes every failed and late call. New engine per synthetic or isolated frame, one engine per sequence for the four L7 takes (54/54/28/54), one shared engine for the mixed sequence.

### Refit the distributed tree

The local experiment freezes the first observed graph per training image and its simulator projections in `training-inputs.tar.gz`. This archive is external to the source tree. The benchmark example renders the cohort, it does not export those original solver observations. After extracting the archive, run

```sh
python3 -B bench/training/test_fit_lattice.py
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 bench/training/fit_lattice.py train rebuilt.rs
cmp rebuilt.rs crates/qristal-vision/src/lattice_transport/trained.rs
```

The frozen layout is `train/graphs/ablation-fresh-*.e` (zero-based endpoint indices, du, dv, weight), companion `.v` (sensor xy, normalized xy, row-major 2×2 frame, tree uv) and `train/gt/*.csv` (projected corner xy in row-major order). Match at pixel centers with nearest distance below 1.25 px and runner-up gap above 2.5 px. Keep distinct endpoints. Of 288 scenes, 266 had at least 100 usable edges. Excluding graphs with at least 40% disagreement left 257 scenes, 1,685,968 edges, 80,750 disagreements and 3,774 signed cuts. This excludes many basis failures from the fit.

The reference refit used Python 3.12.15, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, tree seed 7 and rustfmt. The generated source matched byte for byte (SHA-256 `f7bf65d2639b5d2b7bf22f00c1efeb368d1a4a309213903c118ed472b189e61d`).

## Paired measurements on Apple M2 Max, December 12, 2026

Each cell gives first and reverse-order exact hits followed by pooled mean milliseconds. The order was Legacy, Native, Analytic, Learned, Learned, Analytic, Native, Legacy. Counts from the two passes refer to the same inputs.

| Input | Legacy | Native | Analytic | Learned |
|---|---:|---:|---:|---:|
| M 96 | 31/31 · 34.98 | 71/75 · 21.90 | 75/76 · 21.19 | 76/76 · 21.13 |
| M 192 | 59/59 · 34.91 | 116/121 · 27.38 | 120/122 · 26.56 | 124/124 · 26.64 |
| Q 96 | 36/36 · 31.64 | 68/68 · 22.34 | 68/69 · 22.08 | 69/69 · 21.90 |
| L7 isolated 190 | 160/161 · 24.84 | 156/162 · 25.78 | 170/170 · 21.22 | 179/179 · 19.46 |
| L7 sequential 190 | 186/186 · 2.48 | 186/186 · 2.62 | 184/185 · 2.55 | 188/187 · 2.21 |
| Mixed replay 582 | 548/548 · 3.46 | 550/551 · 3.23 | 551/551 · 3.21 | 551/551 · 3.22 |
| Original axes 22–25, 28 | 19/19 · 19.10 | 24/24 · 15.15 | 24/24 · 15.10 | 24/24 · 15.01 |

The main synthetic gain came from admission and resolution. On M 192 the fitted policy recovered 67 and 66 cases missed by Legacy but lost two and one. On Q 96 the two runs each gained 35 and lost two. On isolated L7 the fitted policy gained ten and lost one relative to Analytic in each pass. On continuous L7 the default analytic policy lost one to two net hits against Legacy. The second L7 take first decoded on frame two in Legacy and Analytic, and frame one in Learned. Summed decoder time to the first hit went from 57.13/56.59 ms in Legacy to 17.02/19.42 ms in Learned. Capture intervals are excluded.

On M 96, Legacy P50/P95 were 41.84/43.17 ms. Learned reached 16.92/43.02 ms with 15 and 14 late returns. The deadline remains cooperative. Axis 22 L3 and L6 and axis 25 L6 and L7 still missed in both learned passes. No incorrect payload was returned on these positives. Two passes do not establish a significant sub-millisecond difference or a universal advantage. The Android comparison remains a separate experiment.

### Does the signed cut loss itself help?

A second experiment held scheduling, tree splits, verification and the feature map fixed. It compared the tree's original leaf probabilities with the bounded fitted values in reverse-order repeats. The two binaries differed only in the generated reliability parameters and build location. Counts vary slightly from the primary run because each observation has a live deadline.

| Cohort | Classifier only, two passes | With signed cut loss, two passes |
|---|---:|---:|
| M 96 | 76, 76 | 75, 76 |
| M 192 | 124, 125 | 123, 126 |
| Q 96 | 68, 69 | 68, 69 |
| L7 isolated | 178, 178 | 179, 179 |
| L7 sequential | 188, 187 | 187, 188 |

The margin fit improved the sampled cut statistic and added one net isolated L7 hit in each repetition. It did not show a repeatable synthetic recall gain. The improvement over the old engine should be credited primarily to the scheduler and then to local proposal weighting. A useful next comparison would hold out entire fold families and devices, with equal-cost branches evaluated on saved failure graphs.

### Verification

The vision and FFI release suites passed 72 tests each with the default and opt-in configurations. A separate opt-level 2 test profile with debug assertions also passed the 72 tests with the feature enabled. Without optimization the glare deadline and synthetic two-fold tests failed in both the original and updated sources. Their limits were left intact.

In a separate host check, the analytic and learned policies each returned zero symbols on the same 10,000 simulator negatives (indices 0 through 9,999, fresh engine, one symbol, 42 ms, sequential inner pool, eight outer workers). This is an observed result on generated negatives. No device timing or population false-positive bound follows from it.
