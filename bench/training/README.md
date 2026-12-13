# Lattice proposal experiments

The runtime starts with measured image coordinates. It has no access to the simulator, experiment manifests, hashes or expected payload. The analytic build has no fitted tree. The optional edge tree supplies relative weights during address proposals. Adaptive also uses fitted decision tables to rank observations and transport alternatives. All paths use the same verifier. The runtime policy and the derivation of its thresholds are described in [Observation policy](../../docs/OBSERVATION_POLICY.md).

**Scope of the counts below.** The original scheduling study used 1,728 images from 960 parents. For the current Adaptive phase and transport fits, the input archive is `bench/training/transport_trials.json.gz`, with 4,224 exposures from 2,496 parents. The loader checks the decompressed digest and paired groups. Different decisions have different eligible subsets. Reproduce the active tables with `fit_decisions.py OUT --observation phase` and `fit_transport.py OUT` in the training directory.

## Reproduction inputs

The fitted Rust tables are part of the source tree. Building the engine requires no trial files. The optional compressed archives are stored separately. [trials.sha256](trials.sha256) records the SHA-256 of each **compressed** archive. The corresponding loaders check the decompressed data and study-specific structure. An archive name in this guide describes a required input for a particular experiment. A fresh checkout does not include these files.

| Input | Use |
| --- | --- |
| `observation_trials.json.gz` | Initial scheduling and first-address replay |
| `action_trials.json.gz` | Historical action choices |
| `transport_trials.json.gz` | Phase and transport fits used by Adaptive |

With a copy of the three original archives, set `TRIAL_SOURCE` to their directory or HTTPS base URL. The restore step checks hashes before installing missing files and leaves existing files intact. No public mirror is assumed. Run the following from the repository root with Python 3.11 or later, NumPy, SciPy and scikit-learn. For tests without archive access, run only the final command. Missing archive-dependent tests are reported as skips.

```sh
python3 -B bench/training/trial_archives.py --source "$TRIAL_SOURCE"
python3 -B bench/training/trial_archives.py
python3 -B -m unittest discover -s bench/training -v
```

To compare a refit with the embedded decisions, use an empty output directory and the original transport archive.

```sh
out=$(mktemp -d)
python3 -B bench/training/fit_decisions.py "$out" --observation phase
python3 -B bench/training/fit_transport.py "$out"
for file in trained_decisions.rs trained_transport.rs; do
  cmp "$out/$file" "crates/qristal-vision/src/lattice_transport/observation/$file"
done
```

## Replay the observation study

From the repository root, with Python and NumPy available, run

```sh
python3 -B bench/training/fit_schedule.py
python3 -B bench/training/analyze_continuation.py
python3 -B bench/training/analyze_address.py
```

`observation_trials.json.gz` contains the paired synthetic measurements. The decompressed SHA-256 is `f93d97726cd0e96d9e66669173e1208d634ff441f7845ff24b28e4e08004d435`. The programs read this fixed archive. To make a new collection, version the archive, its schema and the comparison explicitly. Replacing it with evaluation images invalidates the reported split.

* Each row has a campaign, key, template family, parent ID, SHA-256 of a canonical binary PGM and SHA-256 of the raw label. There are 576 varied poses and 384 larger symbols. Two optical perturbations of each large symbol give 1,728 views from 960 separate roots. The perturbations share payload, template and parent. All are synthetic.
* 187 images without an entry pose are retained as failures. The others record the three observed spans in pixels and a native refitting cost. Each of 1,541 poses has five observations. N uses native coordinates, R refines the finder observations on the native plane, and C, M, D target 11, 13 and 15 pixels per module for site detection.
* Each observation records detector phase and elapsed microseconds. A graph adds edge and conflict counts, an estimated size and the address alternatives. Equal enlarged phases are charged only once. A native refit has different measurements. A failed acquisition is charged even if no graph results.
* T is the spanning tree. J uses an analytic prior. W, Z, K use the frozen fitted edge reliability and the respective anchor configurations. Lowercase keys select a supported subset from a solve already performed. The tuple is `[solve_us, bounded_read_us, full_read_us, bounded_hit, full_hit, fixed_support, sites, origin_votes]`. The two reads are separate executions of the same proposal. Substitute the full cost when allowed. Adding both would charge the same work twice. Timing noise can make an individual full measurement cheaper. Graph and solve costs are rounded means of the two measurements. The archive matches graph counts, site counts, vote support and scores across the pair. An unavailable or unrenderable proposal stays in the denominator.
* The search enumerates all 60 ordered triples. Each parent has unit total weight in the fitted objective. Six folds leave out one whole template family at a time. Raw hit counts count images. The continuation experiment keeps the deployed first observation, considers only failures with positive time left, and trains a constant or one split for the remaining two views in the other five folds. Its feature vector has only time remaining, first graph size, conflict fraction and best fixed-module score actually attempted. Future observations are outcomes only. The best continuation per image is a diagnostic upper bound.
* The first-address study permits at most one split on conflict fraction, remaining time or graph size. The first observation has already been paid for. Letters T, J and L represent tree, analytic and the fitted prior for this view. Skipping the graph still consumes the measurement time. All later views retain their reference order. The cross-fitted choice is an experiment.
* The replay is an instrumented, isolated proxy. It does not reimplement every queue guard, checkpoint, alias, verifier ledger entry or live processing cost. It predates the final optimizations. Use end-to-end calls to compare latency. A policy learned from a training fold here does not replace the deployed order automatically.

## Where the original paired observations came from

[collect_pairs.py](collect_pairs.py) copies instrumentation into a new build directory. The [driver](intervention_runner.rs) supplies unlabeled input and the [paired probe](paired_probe.rs) measures the alternative transports on the same observation. [collect_routes.py](collect_routes.py) uses the [route runner](paired_route_runner.rs) and [replay clock](paired_route_clock.rs) to branch after the first completed failed phase probe. The training clock can reduce the time available at the branch. Timings from this protocol differ from unmodified wall-clock calls.

These scripts patch a disposable instrumented source snapshot. They document the historical collection procedure. They are outside the production build and depend on the matching source layout. Keep generated copies, paired rows and labels in a private folder. Do not reuse evaluation images for collection.

## Refit and audit the edge prior

The original frozen graph archive is external to this repository. See [lattice transfer](../../docs/LATTICE_TRANSFER.md#refit-the-distributed-tree) for the layout and versions. With that archive extracted as `train` and SciPy and scikit-learn installed, run

```sh
python3 -B -m unittest discover -s bench/training -v
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B bench/training/fit_lattice.py train rebuilt.rs
cmp rebuilt.rs crates/qristal-vision/src/lattice_transport/trained.rs
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B bench/training/validate_lattice.py train
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B bench/training/quantized_margins.py train
```

For the fourth embedded table, [fit_jumps.py](fit_jumps.py) fits a joint distribution over integer jump corrections using the same frozen graph directory. The overflow class has no proposed displacement. Compare the emitted Rust source byte for byte before any formatting.

```sh
out=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -B bench/training/fit_jumps.py train \
  --out "$out/trained_jumps.rs" --metrics "$out/jumps.json"
cmp "$out/trained_jumps.rs" crates/qristal-vision/src/lattice_transport/trained_jumps.rs
```

The graph fingerprint covers every expected training entry, rendering parameters, projected corners and paired vertex and edge files. With original PGM inputs present the full source fingerprint must also match. A historical graph-only refit can reproduce the tree. It cannot establish pixel disjointness. To check sources, supply the complete original images and the additional evaluation folders.

```sh
python3 -B bench/training/audit_splits.py train bench/training/observation_trials.json.gz inspect holdout blind ruled random-folds
```

Every directory contains `fixtures/scenes.tsv` and canonical PGM files. The fourth field is a text label or `hex:` followed by raw payload bytes encoded as hexadecimal. Basenames collide across the historical splits. Pair with a split identifier and the image digest. A repeated digest or shared label across these independent cohorts fails the audit. Repeated-label external captures should be partitioned by source and label, with their groups preserved when reporting uncertainty.

The tree was fitted on graphs acquired on one simulator family. Corner matching uses the pixel-center offset, nearest distance below 1.25 px and second-minus-first distance above 2.5 px. Only edges with distinct matched endpoints contribute to the objective. A scene needs 100 matched edges and a disagreement rate below 40%. These conditions select easier observations. Unmatched corners and failures to acquire a graph are separate end-to-end risks. Neither the template holdout AP nor the edge count estimates the probability of reading an arbitrary QR symbol.

## Compare the classifier and the two region objectives

The margin study uses the same scene and template splits as edge ranking. It evaluates positive one-step margins with continuous and integer weights. A feasibility check attempts to meet the margin of 0.25 for every training cut. The alternate convex control freezes the denominator of each deficit at the classifier mass. With `--export-controls DIR` the program emits `class.rs`, `region.rs` and `convex.rs` to an experiment directory. Choose an empty directory. Only `region.rs` should match the distributed source. Neither alternative is linked into the runtime. The positive-margin lower bound and its limits are derived in the [observation policy](../../docs/OBSERVATION_POLICY.md#region-loss-and-quantization).
