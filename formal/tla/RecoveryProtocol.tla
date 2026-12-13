--------------------------- MODULE RecoveryProtocol --------------------------
EXTENDS Naturals, FiniteSets

\* Bounded model of candidate coverage, optical cache and cross-frame
\* intersection. The classifier has access to cell observations and a
\* quality flag. The independent monitor alone sees the physical truth.
CONSTANT Mutation
Words == {0,1}
Cells == {1,2}
NoWord == 2
Steps == 9
Inputs == {"clear","alias","hidden","weak","negative","complement"}
VARIABLES input, track, frame, left, stage, cell, key, pending,
          checked, found, prior, history, output, resumed, rolled
vars == <<input,track,frame,left,stage,cell,key,pending,checked,
          found,prior,history,output,resumed,rolled>>

Epoch == <<track,frame>>
Truth == IF track = 1 THEN 1 ELSE IF input = "negative" THEN NoWord ELSE 0
Measured == track = 1 \/ input # "weak"
Sensor ==
    CASE track = 1 -> <<{}, {1}>>
      [] input = "clear" -> IF frame = 0 THEN <<{0}, {}>> ELSE <<{}, {0}>>
      [] input = "alias" -> <<{1}, {0}>>
      [] input = "hidden" -> <<{}, {0}>>
      [] input = "weak" -> <<{1}, {}>>
      [] input = "complement" -> IF frame = 0 THEN <<{0}, {1}>> ELSE <<{}, {0}>>
      [] OTHER -> <<{}, {}>>
Support(regionSet) == UNION {Sensor[i] : i \in regionSet}
ObservationSound == Truth = NoWord \/ Truth \in Support(Cells)
Candidates == prior \cap found
Closed == checked = Cells
Active == stage # "Done"

Init ==
    /\ input \in Inputs
    /\ track = 0 /\ frame = 0 /\ left = Steps
    /\ stage = "Select" /\ cell = 1 /\ key = Epoch /\ pending = {}
    /\ checked = {} /\ found = {} /\ prior = Words /\ history = 0
    /\ output = "None" /\ resumed = FALSE /\ rolled = FALSE

Select ==
    /\ stage = "Select" /\ ~Closed
    /\ cell' \in Cells \ checked
    /\ stage' = "Solve" /\ key' = Epoch /\ pending' = Sensor[cell']
    /\ UNCHANGED <<input,track,frame,checked,found,prior,history,output>>

Pause ==
    /\ stage = "Solve"
    /\ stage' = "Paused"
    /\ checked' = IF Mutation = "partial" THEN checked \cup {cell} ELSE checked
    /\ UNCHANGED <<input,track,frame,cell,key,pending,found,prior,history,output>>

Resume ==
    /\ stage = "Paused"
    /\ stage' = "Solve"
    /\ UNCHANGED <<input,track,frame,cell,key,pending,checked,found,prior,history,output>>

Rollback ==
    /\ stage \in {"Paused","Solve"}
    /\ stage' = "Select" /\ pending' = {}
    /\ found' = IF Mutation = "rollback" THEN found \cup pending ELSE found
    /\ UNCHANGED <<input,track,frame,cell,key,checked,prior,history,output>>

Commit ==
    /\ stage = "Solve" /\ key = Epoch
    /\ checked' = checked \cup {cell} /\ found' = found \cup pending
    /\ stage' = "Select" /\ pending' = {}
    /\ UNCHANGED <<input,track,frame,cell,key,prior,history,output>>

\* A new optical frame invalidates any partial observation. Only complete
\* trusted disjunctions can constrain a successor on the same track.
Advance ==
    /\ frame = 0
    /\ frame' = 1
    /\ prior' = IF (Closed \/ Mutation = "prune") /\ Measured THEN Candidates ELSE prior
    /\ stage' = IF Mutation = "cache" THEN stage ELSE "Select"
    /\ pending' = IF Mutation = "cache" THEN pending ELSE {}
    /\ checked' = {} /\ found' = {}
    /\ UNCHANGED <<input,track,cell,key,history,output>>

Replace ==
    /\ track = 0 /\ track' = 1 /\ frame' = 0
    /\ prior' = IF Mutation = "track" THEN prior ELSE Words
    /\ history' = IF Mutation = "track" THEN history ELSE 1
    /\ stage' = "Select" /\ checked' = {} /\ found' = {} /\ pending' = {}
    /\ UNCHANGED <<input,cell,key,output>>

\* This logic does not consult Truth, ObservationSound or Support(Cells).
\* Stopping incomplete is possible at every prefix, including mid-solve.
Decision ==
    IF (Closed \/ Mutation = "shortcut") /\ (Measured \/ Mutation = "quality")
    THEN IF Cardinality(Candidates) = 1 THEN "Global"
         ELSE IF Candidates = {} THEN "Impossible" ELSE "Ambiguous"
    ELSE "Incomplete"

Finish ==
    /\ Active
    /\ output' = Decision /\ stage' = "Done"
    /\ UNCHANGED <<input,track,frame,left,cell,key,pending,checked,found,prior,history,resumed,rolled>>

Progress ==
    /\ Active /\ (left > 0 \/ Mutation = "overspend")
    /\ left' = left - 1
    /\ (Select \/ Pause \/ Resume \/ Rollback \/ Commit \/ Advance \/ Replace)
    /\ resumed' = (resumed \/ (stage = "Paused" /\ stage' = "Solve"))
    /\ rolled' = (rolled \/ (stage \in {"Solve","Paused"} /\ stage' = "Select" /\ checked' = checked /\ Epoch' = Epoch))

Next == Progress \/ Finish \/ (~Active /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Terminates == <> (stage = "Done")

CacheCurrent == stage \in {"Solve","Paused"} => key = Epoch /\ pending = Sensor[cell]
IdentityCurrent == history = track
NoPartialCommit == stage \in {"Solve","Paused"} => cell \notin checked
RollbackClean == found = Support(checked)
PriorSound == Truth = NoWord \/ Truth \in prior
GloballyCertified == output = "Global"
CoverageComplete == Cells \subseteq checked
UniqueWord == Cardinality(prior \cap Support(Cells)) = 1
CertificateSafe ==
    GloballyCertified => CoverageComplete /\ ObservationSound /\ UniqueWord
                         /\ Candidates = {Truth} /\ Truth # NoWord
AbsenceSafe == output = "Impossible" => CoverageComplete /\ ObservationSound
                                       /\ Truth = NoWord /\ (prior \cap Support(Cells)) = {}
BudgetSafe == left \in 0..Steps

\* Reachability checks. Negating each predicate in its own run must
\* produce a trace. Safety cannot pass just because output is unreachable.
NoCertifiedPath == ~GloballyCertified
NoRollbackPath == ~(GloballyCertified /\ rolled)
NoResumePath == ~(GloballyCertified /\ resumed)
NoChangePath == ~(GloballyCertified /\ frame = 1 /\ track = 1)
NoTemporalPath == ~(GloballyCertified /\ frame = 1 /\ prior # Words)
NoInconclusivePath == output # "Incomplete"
NoNegativePath == output # "Impossible"
NoAliasPath == output # "Ambiguous"
=============================================================================
