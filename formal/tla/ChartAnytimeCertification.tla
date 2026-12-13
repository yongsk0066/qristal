-------------------- MODULE ChartAnytimeCertification --------------------
EXTENDS ObservedWord

(*
 * TLA+ Formal Specification of the v0.4 Unified `Lattice-CHART-GICT` Anytime Scheduler
 * (`Rung0 -> Rung1 -> Rung4LatticeChart (Tree -> MinCut -> Chart -> QuotientJoin) -> Rung2 -> Rung3`)
 * coupled with cooperative `AtomicBool` abort (`qristal_engine_request_abort`) and
 * frame-wide `VerificationLedger` budget enforcement.
 *)

MaxLedgerBudget == 16
MaxDeadlineUs == 12

VARIABLES
  phase,                \* "Rung0" | "Rung1" | "Rung4Tree" | "Rung4MinCut" | "Rung4Chart" | "Rung4Join" | "Rung2Deblur" | "Rung3Pde" | "Done"
  clockUs,              \* Monotonic elapsed time in abstract scheduler ticks
  ledgerSpent,          \* Cumulative VerificationLedger spend in 0..MaxLedgerBudget
  abortRequested,       \* External lock-free AtomicBool cancellation signal
  abortObserved,        \* TRUE once scheduler stops due to abortRequested
  triedLatticeChart,    \* Cycle-free monotonic guard ensuring Rung4 runs at most once per pose
  pdeWarmSeeded,        \* TRUE if Rung4 CHART handed a 33x33 control-grid warm start to Rung3 PDE
  dualPersistencyCert,  \* TRUE if Graph-TV KKT dual slack certified persistent lattice vertices
  scene,              \* Authentic QR vs non-QR / impostor frame
  uniqueCodeword,       \* TRUE if codeword survivorship is unique (exact rank(F N_K)=0 or optical separation)
  sharpThreeQuad,       \* TRUE if pose is sharp 3-quad (triggers Rung1 -> Rung4 Smith's Rule escalation)
  canDecodeRung0,       \* TRUE if flat homography suffices
  canDecodeTree,        \* TRUE if spanning-forest lattice tree suffices
  canDecodeChart,       \* TRUE if CHART Rank-1 hinge atlas suffices
  canDecodeJoin,        \* TRUE if disconnected-island Quotient Syndrome Join suffices
  canDecodePde,         \* TRUE if 33x33 PDE phase-field solver suffices
  stepsExecuted,        \* Bounded step counter proving no livelock
  outcome               \* "Pending" | "DecodedCertified" | "Aborted" | "Exhausted" | "Misdecoded"

vars == <<
  phase, clockUs, ledgerSpent, abortRequested, abortObserved, triedLatticeChart,
  pdeWarmSeeded, dualPersistencyCert, scene, uniqueCodeword, sharpThreeQuad,
  canDecodeRung0, canDecodeTree, canDecodeChart, canDecodeJoin, canDecodePde,
  stepsExecuted, outcome
>>

Phases == {
  "Rung0", "Rung1", "Rung4Tree", "Rung4MinCut", "Rung4Chart",
  "Rung4Join", "Rung2Deblur", "Rung3Pde", "Done"
}

Outcomes == {"Pending", "DecodedCertified", "Aborted", "Exhausted", "Misdecoded"}

Init ==
  /\ phase = "Rung0"
  /\ clockUs = 0
  /\ ledgerSpent = 0
  /\ abortRequested \in BOOLEAN
  /\ abortObserved = FALSE
  /\ triedLatticeChart = FALSE
  /\ pdeWarmSeeded = FALSE
  /\ dualPersistencyCert = FALSE
  /\ scene \in Scenes
  /\ uniqueCodeword \in BOOLEAN
  /\ sharpThreeQuad \in BOOLEAN
  /\ canDecodeRung0 \in BOOLEAN
  /\ canDecodeTree \in BOOLEAN
  /\ canDecodeChart \in BOOLEAN
  /\ canDecodeJoin \in BOOLEAN
  /\ canDecodePde \in BOOLEAN
  /\ stepsExecuted = 0
  /\ outcome = "Pending"

\* Lock-free cooperative cancellation from any external thread (e.g. Android UI / CameraX teardown).
ExternalRequestAbort ==
  /\ ~abortRequested
  /\ phase /= "Done"
  /\ abortRequested' = TRUE
  /\ UNCHANGED <<
       phase, clockUs, ledgerSpent, abortObserved, triedLatticeChart,
       pdeWarmSeeded, dualPersistencyCert, scene, uniqueCodeword, sharpThreeQuad,
       canDecodeRung0, canDecodeTree, canDecodeChart, canDecodeJoin, canDecodePde,
       stepsExecuted, outcome
     >>

\* Guarded stop whenever abort is requested OR wall-clock deadline is exhausted.
StopOnAbortOrDeadline ==
  /\ phase /= "Done"
  /\ (abortRequested \/ clockUs >= MaxDeadlineUs)
  /\ phase' = "Done"
  /\ abortObserved' = abortRequested
  /\ outcome' = IF abortRequested THEN "Aborted" ELSE "Exhausted"
  /\ stepsExecuted' = stepsExecuted + 1
  /\ UNCHANGED <<
       clockUs, ledgerSpent, abortRequested, triedLatticeChart,
       pdeWarmSeeded, dualPersistencyCert, scene, uniqueCodeword, sharpThreeQuad,
       canDecodeRung0, canDecodeTree, canDecodeChart, canDecodeJoin, canDecodePde
     >>

StepRung0 ==
  /\ phase = "Rung0"
  /\ ~abortRequested
  /\ clockUs < MaxDeadlineUs
  /\ clockUs' = clockUs + 1
  /\ stepsExecuted' = stepsExecuted + 1
  /\ IF Matches(scene.seen, scene.seen[1]) /\ uniqueCodeword /\ canDecodeRung0 /\ ledgerSpent + 1 <= MaxLedgerBudget
     THEN
       /\ ledgerSpent' = ledgerSpent + 1
       /\ phase' = "Done"
       /\ outcome' = Monitor(scene, scene.seen[1], "DecodedCertified")
     ELSE
       /\ ledgerSpent' = IF ledgerSpent + 1 <= MaxLedgerBudget THEN ledgerSpent + 1 ELSE ledgerSpent
       /\ phase' = "Rung1"
       /\ UNCHANGED outcome
  /\ UNCHANGED <<
       abortRequested, abortObserved, triedLatticeChart, pdeWarmSeeded,
       dualPersistencyCert, scene, uniqueCodeword, sharpThreeQuad,
       canDecodeRung0, canDecodeTree, canDecodeChart, canDecodeJoin, canDecodePde
     >>

\* Smith's Rule escalation: sharp 3-quad -> Rung4LatticeChart before Rung2's heavy OTF deblur.
StepRung1 ==
  /\ phase = "Rung1"
  /\ ~abortRequested
  /\ clockUs < MaxDeadlineUs
  /\ clockUs' = clockUs + 1
  /\ stepsExecuted' = stepsExecuted + 1
  /\ IF sharpThreeQuad /\ ~triedLatticeChart
     THEN
       /\ triedLatticeChart' = TRUE
       /\ phase' = "Rung4Tree"
     ELSE
       /\ phase' = "Rung2Deblur"
       /\ UNCHANGED triedLatticeChart
  /\ UNCHANGED <<
       ledgerSpent, abortRequested, abortObserved, pdeWarmSeeded,
       dualPersistencyCert, scene, uniqueCodeword, sharpThreeQuad,
       canDecodeRung0, canDecodeTree, canDecodeChart, canDecodeJoin, canDecodePde,
       outcome
     >>

StepRung4Tree ==
  /\ phase = "Rung4Tree"
  /\ ~abortRequested
  /\ clockUs < MaxDeadlineUs
  /\ clockUs' = clockUs + 1
  /\ stepsExecuted' = stepsExecuted + 1
  /\ IF ledgerSpent + 1 > MaxLedgerBudget
     THEN
       /\ phase' = "Done"
       /\ outcome' = "Exhausted"
       /\ UNCHANGED ledgerSpent
     ELSE
       /\ ledgerSpent' = ledgerSpent + 1
       /\ IF Matches(scene.seen, scene.seen[1]) /\ uniqueCodeword /\ canDecodeTree
          THEN
            /\ phase' = "Done"
            /\ outcome' = Monitor(scene, scene.seen[1], "DecodedCertified")
          ELSE
            /\ phase' = "Rung4MinCut"
            /\ UNCHANGED outcome
  /\ UNCHANGED <<
       abortRequested, abortObserved, triedLatticeChart, pdeWarmSeeded,
       dualPersistencyCert, scene, uniqueCodeword, sharpThreeQuad,
       canDecodeRung0, canDecodeTree, canDecodeChart, canDecodeJoin, canDecodePde
     >>

StepRung4MinCut ==
  /\ phase = "Rung4MinCut"
  /\ ~abortRequested
  /\ clockUs < MaxDeadlineUs
  /\ clockUs' = clockUs + 1
  /\ stepsExecuted' = stepsExecuted + 1
  /\ dualPersistencyCert' = TRUE
  /\ phase' = "Rung4Chart"
  /\ UNCHANGED <<
       ledgerSpent, abortRequested, abortObserved, triedLatticeChart,
       pdeWarmSeeded, scene, uniqueCodeword, sharpThreeQuad,
       canDecodeRung0, canDecodeTree, canDecodeChart, canDecodeJoin, canDecodePde,
       outcome
     >>

StepRung4Chart ==
  /\ phase = "Rung4Chart"
  /\ ~abortRequested
  /\ clockUs < MaxDeadlineUs
  /\ clockUs' = clockUs + 1
  /\ stepsExecuted' = stepsExecuted + 1
  /\ IF ledgerSpent + 2 > MaxLedgerBudget
     THEN
       /\ phase' = "Done"
       /\ outcome' = "Exhausted"
       /\ UNCHANGED <<ledgerSpent, pdeWarmSeeded>>
     ELSE
       /\ ledgerSpent' = ledgerSpent + 2
       /\ IF Matches(scene.seen, scene.seen[1]) /\ uniqueCodeword /\ canDecodeChart
          THEN
            /\ phase' = "Done"
            /\ outcome' = Monitor(scene, scene.seen[1], "DecodedCertified")
            /\ UNCHANGED pdeWarmSeeded
          ELSE
            /\ phase' = "Rung4Join"
            /\ pdeWarmSeeded' = TRUE
            /\ UNCHANGED outcome
  /\ UNCHANGED <<
       abortRequested, abortObserved, triedLatticeChart, dualPersistencyCert,
       scene, uniqueCodeword, sharpThreeQuad,
       canDecodeRung0, canDecodeTree, canDecodeChart, canDecodeJoin, canDecodePde
     >>

StepRung4Join ==
  /\ phase = "Rung4Join"
  /\ ~abortRequested
  /\ clockUs < MaxDeadlineUs
  /\ clockUs' = clockUs + 1
  /\ stepsExecuted' = stepsExecuted + 1
  /\ IF ledgerSpent + 2 > MaxLedgerBudget
     THEN
       /\ phase' = "Done"
       /\ outcome' = "Exhausted"
       /\ UNCHANGED ledgerSpent
     ELSE
       /\ ledgerSpent' = ledgerSpent + 2
       /\ IF Matches(scene.seen, scene.seen[1]) /\ uniqueCodeword /\ canDecodeJoin
          THEN
            /\ phase' = "Done"
            /\ outcome' = Monitor(scene, scene.seen[1], "DecodedCertified")
          ELSE
            /\ phase' = IF sharpThreeQuad THEN "Rung2Deblur" ELSE "Rung3Pde"
            /\ UNCHANGED outcome
  /\ UNCHANGED <<
       abortRequested, abortObserved, triedLatticeChart, pdeWarmSeeded,
       dualPersistencyCert, scene, uniqueCodeword, sharpThreeQuad,
       canDecodeRung0, canDecodeTree, canDecodeChart, canDecodeJoin, canDecodePde
     >>

StepRung2Deblur ==
  /\ phase = "Rung2Deblur"
  /\ ~abortRequested
  /\ clockUs < MaxDeadlineUs
  /\ clockUs' = clockUs + 2
  /\ stepsExecuted' = stepsExecuted + 1
  /\ IF ~triedLatticeChart
     THEN
       /\ triedLatticeChart' = TRUE
       /\ phase' = "Rung4Tree"
     ELSE
       /\ phase' = "Rung3Pde"
       /\ UNCHANGED triedLatticeChart
  /\ UNCHANGED <<
       ledgerSpent, abortRequested, abortObserved, pdeWarmSeeded,
       dualPersistencyCert, scene, uniqueCodeword, sharpThreeQuad,
       canDecodeRung0, canDecodeTree, canDecodeChart, canDecodeJoin, canDecodePde,
       outcome
     >>

StepRung3Pde ==
  /\ phase = "Rung3Pde"
  /\ ~abortRequested
  /\ clockUs < MaxDeadlineUs
  /\ clockUs' = clockUs + 2
  /\ stepsExecuted' = stepsExecuted + 1
  /\ IF ledgerSpent + 2 > MaxLedgerBudget
     THEN
       /\ phase' = "Done"
       /\ outcome' = "Exhausted"
       /\ UNCHANGED ledgerSpent
     ELSE
       /\ ledgerSpent' = ledgerSpent + 2
       /\ phase' = "Done"
       /\ outcome' = IF Matches(scene.seen, scene.seen[1]) /\ uniqueCodeword /\ canDecodePde
                     THEN Monitor(scene, scene.seen[1], "DecodedCertified")
                     ELSE "Exhausted"
  /\ UNCHANGED <<
       abortRequested, abortObserved, triedLatticeChart, pdeWarmSeeded,
       dualPersistencyCert, scene, uniqueCodeword, sharpThreeQuad,
       canDecodeRung0, canDecodeTree, canDecodeChart, canDecodeJoin, canDecodePde
     >>

DoneStutter ==
  /\ phase = "Done"
  /\ UNCHANGED vars

Next ==
  \/ ExternalRequestAbort
  \/ StopOnAbortOrDeadline
  \/ StepRung0
  \/ StepRung1
  \/ StepRung4Tree
  \/ StepRung4MinCut
  \/ StepRung4Chart
  \/ StepRung4Join
  \/ StepRung2Deblur
  \/ StepRung3Pde
  \/ DoneStutter

Fairness ==
  /\ WF_vars(StopOnAbortOrDeadline)
  /\ WF_vars(StepRung0)
  /\ WF_vars(StepRung1)
  /\ WF_vars(StepRung4Tree)
  /\ WF_vars(StepRung4MinCut)
  /\ WF_vars(StepRung4Chart)
  /\ WF_vars(StepRung4Join)
  /\ WF_vars(StepRung2Deblur)
  /\ WF_vars(StepRung3Pde)

Spec == Init /\ [][Next]_vars /\ Fairness

\* ==================== SAFETY & LIVENESS INVARIANTS ====================

TypeOK ==
  /\ phase \in Phases
  /\ outcome \in Outcomes
  /\ ledgerSpent >= 0
  /\ clockUs >= 0
  /\ stepsExecuted >= 0

LedgerWithinAlpha ==
  ledgerSpent <= MaxLedgerBudget

MonotonicNoCycleEscalation ==
  /\ stepsExecuted <= 10
  /\ (phase \in {"Rung4Tree", "Rung4MinCut", "Rung4Chart", "Rung4Join"}) => triedLatticeChart

AbortSafe ==
  abortObserved => (phase = "Done" /\ outcome = "Aborted")

CertifiedOutputSound ==
  /\ outcome /= "Misdecoded"
  /\ (outcome = "DecodedCertified") =>
       (phase = "Done" /\ scene.actual \in {0,1} /\ uniqueCodeword /\ ledgerSpent <= MaxLedgerBudget)

AlwaysTerminates ==
  <>(phase = "Done" /\ outcome \in {"DecodedCertified", "Aborted", "Exhausted"})

==========================================================================
