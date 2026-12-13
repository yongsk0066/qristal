------------------------ MODULE GictUnifiedKernel ------------------------
EXTENDS ObservedWord

(*
 * TLA+ Formal Specification of the Unified GASI + GICT Single-Kernel Protocol
 * (`SurfaceFieldSolver` <-> `CodewordQuotientRank(F N_K)` <-> `TwoTierTopologicalCode`
 *  <-> `BlockSchurQuotientSolver` <-> `WalshQuotient4Lane` <-> `VerificationLedger`).
 *
 * Incorporates Second-Round Mathematical Refinements:
 *   1. Exact Codeword Quotient Identifiability (`k_alias = rank(F N_K) = 0`), valid
 *      even when blocks do NOT satisfy MDS Spatial Witness (`allBlocksWitness = FALSE`)!
 *   2. `d_G` Lower Bound as a Sufficient Certification Flag (`wCertified`) rather than
 *      an unsound hard pre-reject (`d_G_lb <= 2t` does NOT imply undecodable!).
 *   3. Consistent-But-Wrong `T` Recovery (`wTopoConsistentWrong`): Even if a heuristic
 *      `T1/T2` constraint `T z* != b` happens to be algebraically consistent in quotient
 *      space yet fails downstream anchor/grammar verification, Tier-2 unpinned `global_q`
 *      STILL executes and recovers the authentic codeword!
 *   4. Deterministic Phase-A Multi-Block Pre-Screen (`wPhaseAPassed`) burns 0 ledger mass
 *      on misaligned multi-block poses before Phase B touches `VerificationLedger`.
 *)

Workers == {1, 2}
MaxLedgerBudget == 16          \* Scaled units of 2^-28 (16 * 2^-28 = 2^-24 algebraic ledger cap)
TotalParityBits == 128

VARIABLES
  ledgerSpent,          \* Atomic shared frame ledger mass in 0..MaxLedgerBudget
  wPhase,               \* "Init" | "Tier1Topo" | "Tier2Unpinned" | "Done"
  scenes,             \* Authentic QR vs non-QR / BCH-shell impostor
  wPhaseAViable,        \* TRUE iff deterministic Phase-A multi-block scan has <= max_rescues
  wExactAliasZeroT1,    \* TRUE iff exact rank(F N_{K,Tier1}) == 0
  wExactAliasZeroT2,    \* TRUE iff exact rank(F N_{K,Tier2}) == 0 (implies T1 when T1 \subseteq T2)
  wTopoAvailable,           \* A topological candidate was proposed
  wTopoConsistentWrong, \* An alternative shift changes the proposed bit
  wOptSep,              \* TRUE iff Walsh-Quotient optical distance d_opt > 2 * eta
  wDistLbOk,            \* TRUE iff punctured distance lower bound d_G_lb > 2 * t_extra
  wPreRejected,         \* TRUE iff deterministically rejected in Phase A (0 ledger burn!)
  wChargedThisTask,     \* Ledger units charged by this worker task
  wCertifiedDual,       \* TRUE iff emitted decode also carries rigorous d_G_lb > 2t \/ d_opt > 2*eta cert
  wParityTuple,         \* <<r_e, r_g, r_v>> recorded upon emission
  wOutcome              \* "Pending" | "Rejected" | "DecodedUnique" | "Misdecoded"

vars == <<
  ledgerSpent, wPhase, scenes, wPhaseAViable, wExactAliasZeroT1,
  wExactAliasZeroT2, wTopoAvailable, wTopoConsistentWrong, wOptSep, wDistLbOk,
  wPreRejected, wChargedThisTask, wCertifiedDual, wParityTuple, wOutcome
>>

TrialCost(tier1, aliasZero) ==
  IF tier1 /\ aliasZero THEN 1 ELSE 2

Init ==
  /\ ledgerSpent = 0
  /\ wPhase = [w \in Workers |-> "Init"]
  /\ scenes \in [Workers -> Scenes]
  /\ wPhaseAViable \in [Workers -> BOOLEAN]
  /\ wExactAliasZeroT2 \in [Workers -> BOOLEAN]
  \* Adding linear constraints T shrinks K (K_T1 \subseteq K_T2), so rank(F N_{K,T2})=0 => rank(F N_{K,T1})=0!
  /\ wExactAliasZeroT1 \in [Workers -> BOOLEAN]
  /\ \A w \in Workers : wExactAliasZeroT2[w] => wExactAliasZeroT1[w]
  /\ wTopoAvailable \in [Workers -> BOOLEAN]
  /\ wTopoConsistentWrong \in [Workers -> BOOLEAN]
  /\ wOptSep \in [Workers -> BOOLEAN]
  /\ wDistLbOk \in [Workers -> BOOLEAN]
  /\ wPreRejected = [w \in Workers |-> FALSE]
  /\ wChargedThisTask = [w \in Workers |-> 0]
  /\ wCertifiedDual = [w \in Workers |-> FALSE]
  /\ wParityTuple = [w \in Workers |-> <<0, 0, TotalParityBits>>]
  /\ wOutcome = [w \in Workers |-> "Pending"]

\* Step 1: Deterministic Phase-A Multi-Block Bounded-Distance Scan (ZERO ledger burn!).
\* NOTE: `wDistLbOk = FALSE` does NOT hard-reject here (a slack lower bound is not impossibility!).
RunPhaseAPreScreen(w) ==
  /\ wPhase[w] = "Init"
  /\ IF ~wPhaseAViable[w]
     THEN
       /\ wPhase' = [wPhase EXCEPT ![w] = "Done"]
       /\ wPreRejected' = [wPreRejected EXCEPT ![w] = TRUE]
       /\ wOutcome' = [wOutcome EXCEPT ![w] = "Rejected"]
       /\ UNCHANGED <<ledgerSpent, scenes, wPhaseAViable, wExactAliasZeroT1,
                      wExactAliasZeroT2, wTopoAvailable, wTopoConsistentWrong, wOptSep,
                      wDistLbOk, wChargedThisTask, wCertifiedDual, wParityTuple>>
     ELSE
       /\ wPhase' = [wPhase EXCEPT ![w] = "Tier1Topo"]
       /\ UNCHANGED <<ledgerSpent, scenes, wPhaseAViable, wExactAliasZeroT1,
                      wExactAliasZeroT2, wTopoAvailable, wTopoConsistentWrong, wOptSep,
                      wDistLbOk, wPreRejected, wChargedThisTask, wCertifiedDual,
                      wParityTuple, wOutcome>>

\* Step 2: Tier-1 Constrained Solve (with heuristic T1 anchor pins + T2 smooth edges).
\* Even if `~wTopoAvailable /\ wTopoConsistentWrong` (quotient consistent on a wrong branch!),
\* downstream full-block GF(256) syndrome + optical anchor (`>= 0.76`) + ISO MDL grammar
\* rejects the wrong branch and transitions cleanly to `Tier2Unpinned`!
Proposal(y, flip) == IF flip THEN 1 - y[1] ELSE y[1]

RunTier1TopoSolve(w) ==
  /\ wPhase[w] = "Tier1Topo"
  /\ LET cost == TrialCost(TRUE, wExactAliasZeroT1[w])
         re == 48
         rg == 6
         rv == TotalParityBits - re - rg
         canIdentifyCodeword == wExactAliasZeroT1[w] \/ wOptSep[w]
     IN
       IF ledgerSpent + cost > MaxLedgerBudget
       THEN
         /\ wPhase' = [wPhase EXCEPT ![w] = "Done"]
         /\ wOutcome' = [wOutcome EXCEPT ![w] = "Rejected"]
         /\ UNCHANGED <<ledgerSpent, scenes, wPhaseAViable, wExactAliasZeroT1,
                        wExactAliasZeroT2, wTopoAvailable, wTopoConsistentWrong, wOptSep,
                        wDistLbOk, wPreRejected, wChargedThisTask, wCertifiedDual,
                        wParityTuple>>
       ELSE
         /\ ledgerSpent' = ledgerSpent + cost
         /\ wChargedThisTask' = [wChargedThisTask EXCEPT ![w] = @ + cost]
         /\ IF wTopoAvailable[w] /\ canIdentifyCodeword /\ Matches(scenes[w].seen, Proposal(scenes[w].seen, wTopoConsistentWrong[w]))
            THEN
              /\ wPhase' = [wPhase EXCEPT ![w] = "Done"]
              /\ wParityTuple' = [wParityTuple EXCEPT ![w] = <<re, rg, rv>>]
              /\ wCertifiedDual' = [wCertifiedDual EXCEPT ![w] = (wDistLbOk[w] \/ wOptSep[w])]
              /\ wOutcome' = [wOutcome EXCEPT ![w] = Monitor(scenes[w], Proposal(scenes[w].seen, wTopoConsistentWrong[w]), "DecodedUnique")]
            ELSE
              \* Covers BOTH inconsistent T AND consistent-but-wrong T (`wTopoConsistentWrong`)!
              /\ wPhase' = [wPhase EXCEPT ![w] = "Tier2Unpinned"]
              /\ UNCHANGED <<wCertifiedDual, wParityTuple, wOutcome>>
         /\ UNCHANGED <<scenes, wPhaseAViable, wExactAliasZeroT1, wExactAliasZeroT2,
                        wTopoAvailable, wTopoConsistentWrong, wOptSep, wDistLbOk, wPreRejected>>

\* Step 3: Tier-2 Unpinned & Unconstrained `global_q` Fallback (recovers prior to T1/T2!)
RunTier2UnpinnedFallback(w) ==
  /\ wPhase[w] = "Tier2Unpinned"
  /\ LET cost == TrialCost(FALSE, wExactAliasZeroT2[w])
         re == 48
         rg == 12
         rv == TotalParityBits - re - rg
         canIdentifyTier2 == wExactAliasZeroT2[w] \/ wOptSep[w]
     IN
       IF ledgerSpent + cost > MaxLedgerBudget \/ ~canIdentifyTier2
       THEN
         /\ wPhase' = [wPhase EXCEPT ![w] = "Done"]
         /\ wOutcome' = [wOutcome EXCEPT ![w] = "Rejected"]
         /\ UNCHANGED <<ledgerSpent, scenes, wPhaseAViable, wExactAliasZeroT1,
                        wExactAliasZeroT2, wTopoAvailable, wTopoConsistentWrong, wOptSep,
                        wDistLbOk, wPreRejected, wChargedThisTask, wCertifiedDual,
                        wParityTuple>>
       ELSE
         /\ ledgerSpent' = ledgerSpent + cost
         /\ wChargedThisTask' = [wChargedThisTask EXCEPT ![w] = @ + cost]
         /\ wPhase' = [wPhase EXCEPT ![w] = "Done"]
         /\ IF Matches(scenes[w].seen, Recovery(scenes[w].seen))
            THEN
              /\ wParityTuple' = [wParityTuple EXCEPT ![w] = <<re, rg, rv>>]
              /\ wCertifiedDual' = [wCertifiedDual EXCEPT ![w] = (wDistLbOk[w] \/ wOptSep[w])]
              /\ wOutcome' = [wOutcome EXCEPT ![w] = Monitor(scenes[w], Recovery(scenes[w].seen), "DecodedUnique")]
            ELSE
              /\ wOutcome' = [wOutcome EXCEPT ![w] = "Rejected"]
              /\ UNCHANGED <<wCertifiedDual, wParityTuple>>
         /\ UNCHANGED <<scenes, wPhaseAViable, wExactAliasZeroT1, wExactAliasZeroT2,
                        wTopoAvailable, wTopoConsistentWrong, wOptSep, wDistLbOk, wPreRejected>>

AllDoneStutter ==
  /\ \A w \in Workers : wPhase[w] = "Done"
  /\ UNCHANGED vars

Next ==
  \/ \E w \in Workers :
       \/ RunPhaseAPreScreen(w)
       \/ RunTier1TopoSolve(w)
       \/ RunTier2UnpinnedFallback(w)
  \/ AllDoneStutter

Fairness ==
  \A w \in Workers :
    /\ WF_vars(RunPhaseAPreScreen(w))
    /\ WF_vars(RunTier1TopoSolve(w))
    /\ WF_vars(RunTier2UnpinnedFallback(w))

Spec == Init /\ [][Next]_vars /\ Fairness

\* ==================== SAFETY & LIVENESS INVARIANTS ====================

LedgerBudgetNeverExceeded ==
  /\ ledgerSpent >= 0
  /\ ledgerSpent <= MaxLedgerBudget

ZeroLedgerBurnOnPreReject ==
  \A w \in Workers : wPreRejected[w] => (wChargedThisTask[w] = 0)

NoSilentAliasMisdecode ==
  \A w \in Workers :
    /\ wOutcome[w] /= "Misdecoded"
    /\ (wOutcome[w] = "DecodedUnique") =>
         /\ scenes[w].actual \in {0,1}
         /\ ((wTopoAvailable[w] /\ wExactAliasZeroT1[w]) \/ wExactAliasZeroT2[w] \/ wOptSep[w])
    /\ wCertifiedDual[w] => (wOutcome[w] = "DecodedUnique" /\ (wDistLbOk[w] \/ wOptSep[w]))

\* Even when `wDistLbOk = FALSE` (slack lower bound!) AND `wTopoAvailable = FALSE` AND
\* `wTopoConsistentWrong = TRUE` (consistent-but-wrong T1/T2!), an authentic QR with
\* `rank(F N_{K,T2}) = 0` (`wExactAliasZeroT2 = TRUE`) STILL recovers uniquely via Tier-2!
GaugeInvarianceAndSoftFallbackSafe ==
  \A w \in Workers :
    (wPhase[w] = "Done"
     /\ scenes[w].actual \in {0,1}
     /\ wPhaseAViable[w]
     /\ wExactAliasZeroT2[w]
     /\ ledgerSpent + 2 <= MaxLedgerBudget) =>
      (wOutcome[w] = "DecodedUnique")

ParityConservationIdentity ==
  \A w \in Workers :
    LET tup == wParityTuple[w]
    IN tup[1] + tup[2] + tup[3] = TotalParityBits /\ tup[3] >= 0

AlwaysTerminates ==
  <>(\A w \in Workers : wPhase[w] = "Done" /\ wOutcome[w] \in {"DecodedUnique", "Rejected"})

==========================================================================
