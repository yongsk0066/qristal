-------------------- MODULE GictBlockSchurEquivalence --------------------
EXTENDS Integers, FiniteSets

(*
 * Exhaustive Finite-Field F_2 State-Space Verification of:
 *   1. Equivalence of Block-Diagonal Schur Quotient Kernel `ker(pi_E H D)`
 *      across Witness Blocks and Disjoint-Support Observable Indicator `D_j^obs != 0`,
 *   2. Exact Rank Factorization `rank(pi_E H D) = Cardinality({j : D_j^obs /= 0})`,
 *   3. Exact Topological Geometry Code Joint Nullity `k_geom = |J| - rank(T_J)`
 *      for `C_T = ker T` (`z_1 + z_2 = 0` and `z_3 + z_4 = 0` pairwise smoothness code),
 *   4. Codeword Gauge Invariance: whenever `h \in ker(pi_E H D)` under MDS Witness,
 *      `D h` is supported 100% inside erased bits `U`, so `c(z + h, x + D h) = c(z, x)`.
 *)

CONSTANT BitsPerBasin

Basins == 1..4
Bits == 1..(4 * BitsPerBasin)
BasinBits(j) == ((j - 1) * BitsPerBasin + 1)..(j * BitsPerBasin)

Xor(a, b) == (a + b) % 2

VARIABLES
  flipBit,      \* flipBit[i] \in {0, 1}: whether shifting its owning basin flips bit i
  erasedBit,    \* erasedBit[i] \in {0, 1}: whether bit i is in erasure set U
  useTopoPair,  \* BOOLEAN: whether pairwise Topological Code T = {z1+z2=0, z3+z4=0} is active
  checked

vars == <<flipBit, erasedBit, useTopoPair, checked>>

Init ==
  /\ flipBit \in [Bits -> {0, 1}]
  /\ erasedBit \in [Bits -> {0, 1}]
  /\ useTopoPair \in BOOLEAN
  /\ checked = FALSE

Step ==
  /\ ~checked
  /\ checked' = TRUE
  /\ UNCHANGED <<flipBit, erasedBit, useTopoPair>>

Stutter ==
  /\ checked
  /\ UNCHANGED vars

Next == Step \/ Stutter
Spec == Init /\ [][Next]_vars /\ WF_vars(Step)

SpatialFlipAt(h, i) ==
  LET j == ((i - 1) \div BitsPerBasin) + 1
  IN h[j] * flipBit[i]

InQuotientKernel(h) ==
  \E e \in [Bits -> {0, 1}] :
    /\ (\A i \in Bits : erasedBit[i] = 0 => e[i] = 0)
    /\ (\A i \in Bits : Xor(SpatialFlipAt(h, i), e[i]) = 0)

IsObservableBasin(j) ==
  \E i \in BasinBits(j) : flipBit[i] = 1 /\ erasedBit[i] = 0

UnobservableBasinsJ ==
  {j \in Basins : ~IsObservableBasin(j)}

InTopologicalCode(h) ==
  IF useTopoPair
  THEN Xor(h[1], h[2]) = 0 /\ Xor(h[3], h[4]) = 0
  ELSE TRUE

AllVectorsH == [Basins -> {0, 1}]

AlgKernelSet == {h \in AllVectorsH : InQuotientKernel(h)}
JointKernelSet == {h \in AllVectorsH : InQuotientKernel(h) /\ InTopologicalCode(h)}

Pow2(k) ==
  IF k = 0 THEN 1
  ELSE IF k = 1 THEN 2
  ELSE IF k = 2 THEN 4
  ELSE IF k = 3 THEN 8
  ELSE 16

RankTJ ==
  IF ~useTopoPair
  THEN 0
  ELSE (IF ({1, 2} \cap UnobservableBasinsJ) /= {} THEN 1 ELSE 0)
     + (IF ({3, 4} \cap UnobservableBasinsJ) /= {} THEN 1 ELSE 0)

GeometricRankFactorizationHolds ==
  /\ Cardinality(AlgKernelSet) = Pow2(Cardinality(UnobservableBasinsJ))
  /\ \A h \in AlgKernelSet : \A j \in Basins : IsObservableBasin(j) => h[j] = 0

TopologicalCodeDimensionHolds ==
  /\ Cardinality(JointKernelSet) = Pow2(Cardinality(UnobservableBasinsJ) - RankTJ)
  /\ (useTopoPair /\ Cardinality(UnobservableBasinsJ) < 2) => (Cardinality(JointKernelSet) = 1)

CodewordGaugeInvarianceHolds ==
  \A h \in AlgKernelSet :
    \A i \in Bits : erasedBit[i] = 0 => SpatialFlipAt(h, i) = 0

AlwaysTerminates == <>(checked = TRUE)

==========================================================================
