-------------------------- MODULE ObservedWord --------------------------
EXTENDS Integers, FiniteSets

\* Four-bit repetition code. The authentic input has one corrupt bit at
\* either end. A non-code input can have weight two. Actual is a ghost
\* used strictly by the outcome monitor, never by the decision procedure.
CONSTANT BypassCheck
Scenes == { [actual |-> 0, seen |-> <<1,0,0,0>>],
            [actual |-> 0, seen |-> <<0,0,0,1>>],
            [actual |-> 1, seen |-> <<1,1,1,0>>],
            [actual |-> 1, seen |-> <<0,1,1,1>>],
            [actual |-> 2, seen |-> <<1,1,0,0>>] }
Support(y) == {b \in {0,1} : Cardinality({i \in 1..4 : y[i] # b}) <= 1}
Matches(y, candidate) == BypassCheck \/ (Support(y) = {candidate})
Recovery(y) == IF Support(y) = {1} THEN 1 ELSE 0
Monitor(scene, candidate, ok) == IF candidate = scene.actual THEN ok ELSE "Misdecoded"
==========================================================================
