--------------------------- MODULE LatticeFrontier ---------------------------
EXTENDS Naturals, FiniteSets

\* One exposure, two possible calls per graph, three small contracts.
\* A result stops this first-hit machine. It never certifies uniqueness.
\* "defer" reserves an unstarted ticket. "pause" keeps a charged prefix.
\* Exposure invalidation and global certification are in RecoveryProtocol.
CONSTANT Mutation
VARIABLES target, split, tier, cursor, created, ready, deferred, paused, active,
          terminal, started, history, paid, spent, attempts, result, overtook

vars == <<target, split, tier, cursor, created, ready, deferred, paused, active,
          terminal, started, history, paid, spent, attempts, result, overtook>>

Jobs == 1..3
Limit == <<3,4,5>>
Live == IF active = 0 THEN {} ELSE {active}
Fresh == result = 0 /\ active = 0
HasNext == cursor \in Jobs
Idle == ~HasNext /\ ready = {}
Done == result # 0 \/ (active = 0 /\ Idle /\
        (tier = 3 \/ (paused = {} /\ deferred = {})))
Need(j) == IF j = 2 /\ j \notin started THEN 2 ELSE 1
Fits(j) == spent + Need(j) <= Limit[tier]
Head(j) == j \in ready /\ \A k \in ready : j <= k
HaveWork == \E j \in ready : Fits(j)
Open == tier < 3 /\ (deferred # {} \/ paused # {})

Init ==
  /\ target \in Jobs \cup {0} /\ split \in SUBSET Jobs
  /\ tier = 1 /\ cursor = 1 /\ created = {} /\ ready = {}
  /\ deferred = {} /\ paused = {} /\ active = 0 /\ terminal = {}
  /\ started = {} /\ history = {} /\ paid = {} /\ spent = 0
  /\ attempts = 0 /\ result = 0 /\ overtook = FALSE

Generate ==
  /\ Fresh /\ HasNext /\ ready = {}
  /\ created' = created \cup {cursor} /\ ready' = {cursor}
  /\ cursor' = IF Mutation = "generator" THEN 4 ELSE cursor + 1
  /\ UNCHANGED <<tier, deferred, paused, active, terminal, started, history,
                 paid, spent, attempts, result, overtook>>

Defer(j) ==
  /\ Fresh /\ Head(j) /\ ~Fits(j)
  /\ ready' = ready \ {j} /\ deferred' = deferred \cup {j}
  /\ attempts' = attempts + (IF Mutation = "retry" THEN 1 ELSE 0)
  /\ UNCHANGED <<tier, cursor, created, paused, active, terminal, started,
                 history, paid, spent, result, overtook>>

Start(j) ==
  /\ Fresh /\ Head(j) /\ Fits(j)
  /\ ready' = ready \ {j} /\ active' = j
  /\ attempts' = attempts + 1 /\ started' = started \cup {j}
  /\ UNCHANGED <<tier, cursor, created, deferred, paused, terminal,
                 history, paid, spent, result, overtook>>

\* A prefix may have paid for an unsuccessful verifier before suspension.
\* A second step is a distinct read. Completed charge ids are never reusable.
Unit ==
  LET j == active
      k == IF <<j,1>> \in paid THEN 2 ELSE 1
      suspend == k = 1 /\ j \in split
      charge == IF Mutation = "repeat" THEN <<j,1>> ELSE <<j,k>>
  IN /\ j # 0 /\ result = 0
     /\ paid' = paid \cup {charge} /\ spent' = spent + 1
     /\ active' = 0
     /\ paused' = IF suspend /\ Mutation # "lost" THEN paused \cup {j} ELSE paused
     /\ deferred' = IF suspend /\ Mutation = "duplicate" THEN deferred \cup {j} ELSE deferred
     /\ terminal' = IF suspend THEN terminal ELSE terminal \cup {j}
     /\ history' = IF suspend /\ Mutation # "history" THEN history ELSE history \cup {j}
     /\ result' = IF ~suspend /\ target = j THEN j ELSE 0
     /\ UNCHANGED <<tier, cursor, created, ready, attempts, started, overtook>>

Extend ==
  /\ Fresh /\ Open /\ (Idle \/ (Mutation = "overtake" /\ HaveWork))
  /\ tier' = tier + 1 /\ ready' = ready \cup deferred \cup paused
  /\ deferred' = {} /\ paused' = {}
  /\ spent' = IF Mutation = "refund" THEN 0 ELSE spent
  /\ overtook' = (overtook \/ HaveWork)
  /\ UNCHANGED <<cursor, created, active, terminal, started, history,
                 paid, attempts, result>>

Step == UNCHANGED <<target, split>> /\
        (Generate \/ (\E j \in Jobs : Defer(j) \/ Start(j)) \/ Unit \/ Extend)
Next == Step \/ (Done /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars /\ WF_vars(Step)

Generator == created = 1..(cursor-1)
Ownership == created = ready \cup paused \cup deferred \cup Live \cup terminal
Exclusive == Cardinality(created) = Cardinality(ready) + Cardinality(paused) +
              Cardinality(deferred) + Cardinality(Live) + Cardinality(terminal)
OnlyFinished == history = terminal /\ history \subseteq started
NoRefund == spent = Cardinality(paid) /\ spent <= Limit[tier]
ActualAttempts == attempts = Cardinality(paid) + Cardinality(Live)
ShortFirst == ~overtook
Absorbing == result # 0 => result = target /\ result \in terminal
Terminates == <>Done

\* Test that interesting branches are reachable by checking their negations.
NoTwoPaused == ~(paused = {1,2} /\ result = 3)
NoResume == ~(\E j \in Jobs : <<j,2>> \in paid)
NoHeld == deferred = {}
NoIncomplete == ~(Done /\ result = 0 /\ terminal # Jobs)
=============================================================================
