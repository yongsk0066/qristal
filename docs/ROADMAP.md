# 0.6 research plan

Start from the [0.5.0 measurements](BENCHMARKS.md). The items below are experiments with explicit comparisons. Results from future builds belong in new reports.

## 1. Explain a late return and an earlier miss

One live SDK call took 42.922 ms. A separate host miss took 48.704 ms. Track the interval from dispatch through worker completion, join, graph storage, verification and return. Split time spent running from time spent waiting. Record the phase and cursor that reached the last safe cancellation point.

* Compare the same inputs with the current worker width, a smaller width, earlier admission checks and both changes together. Include trace-off controls. Keep the order of reduction, evidence and verification limits fixed.
* Test the cost of reaching the next safe pause separately from the cost of finishing the whole candidate. Measure return cost by path. Check that interrupted work has exactly one owner and that a refused dispatch cannot count as a failed observation.
* Exercise 16, 42 and 60 ms on a deterministic action clock. Check first accepted bytes, centers, scores and trial charges. On the phone reverse the budget and scene orders. Report late misses, late hits, wrong answers and negative alerts separately.

## 2. Improve first acquisition

The saved 530-positive set ranged from 516 to 529 cold hits and 529 to 530 continuous hits. Live L7 yielded 97 / 97 scored frames across six presentations, yet its first-read p95 was 387.90 ms. The smaller mobile images also retained a miss at 42 ms.

Track time to first verified return, acquisitions by frame number and unsuccessful presentations. Compare cold, continuous and new-exposure runs on the same scene schedule. Also count acquisitions for which every preceding call met its deadline. Preserve gains and losses by input, including the Native offline curved subset and the remaining Axes 26–27 cases. Keep the ordinary Analytic build as a control.

## 3. Bound spatial error independently of decoding

On the 123 accepted remeasurements, 45 centers still missed by more than ten pixels. Include examples where the second measurement never ran. Separate role, pitch, relative jump, origin, missing support, interpolation and extrapolation errors with a fixed reference at each intervention. Only the evaluation harness may see the true positions.

Report center error in pixels and local module units, signed orientation, coverage and worst-case error. Preserve both sample grids and compare support against new physical folds with independent landmarks. An overlay change cannot close this investigation.

## 4. Evaluate the next observation policy

Estimate the chance of a first correct return within the remaining time for each available action. Pair an action with its omission from the same observed state. Keep incomplete solves as censored observations for cost estimation. Account for actions sharing the same optical evidence.

Split by parent surface, payload, physical capture session and template family before fitting. Group repeats and derived views. Compare Analytic, the frozen Adaptive policy and one changed component at a time. Include unseen devices and real surfaces. A policy may change the order of measurements. The [recovery contract](RECOVERY_CONTRACT.md) continues to govern acceptance and evidence.
