/-
  Independent executable reference, not a proof by testing. This file
  does not implement Gaussian elimination, the locator recurrence, or a
  witness-guided search. Enumerate all 256 words of an RS(4,1) code,
  and separately all 256 possible states of an eight-bit address system.
  The Rust suite consumes the exact same checked table.
-/
import Std
namespace Qristal.Replay

def xtime (x : Nat) : Nat :=
  if x < 128 then 2*x else (2*x) ^^^ 0x11d

/-- Coefficients of (z+1)(z+2)(z+4) over the QR field are 1,7,14,8. -/
def word (x : Nat) : Nat :=
  let a := xtime x
  let b := xtime a
  let c := xtime b
  x + 256*(x ^^^ a ^^^ b) + 65536*(a ^^^ b ^^^ c) + 16777216*c

def knownMask (seed : Nat) : Nat :=
  match seed % 8 with
  | 0 => 0xffffffff
  | 1 => 0xffff00ff
  | 2 => 0x00ff00ff
  | 3 => 0x0000ff00
  | 4 => 0x00a03800
  | 5 => 0
  | _ => (seed*2654435761+73) % 4294967296

def received (seed : Nat) : Nat :=
  word ((seed*101+17)%256) ^^^
    (match (seed/8)%4 with
     | 0 => 0
     | 1 => 0xe300
     | 2 => 0x2b009a
     | _ => (seed*1640531513+345) % 4294967296)

def numSymbols (d : Nat) : Nat :=
  ((List.range 4).filter (fun j => d / 256^j % 256 != 0)).length

def charge (seed bit : Nat) : Nat := ((bit+seed*3) ^^^ (5*(bit/8)))%5

def threshold (seed d : Nat) : Nat :=
  (List.range 32).foldl (fun t i =>
    if d.testBit i then max t (1+charge seed i) else t) 0

def outcomes (seed : Nat) : List Nat :=
  let mask := knownMask seed
  let symbol := received seed
  let diffs := (List.range 256).map (fun x => (word x ^^^ symbol) &&& mask)
  let cost := diffs.map (threshold seed)
  let first := cost.foldl min 6
  let best := (diffs.zip cost).filter (fun e => e.2 == first)
  let forced := best.foldl (fun a e => a &&& e.1) 0xffffffff
  [seed,symbol,mask,(diffs.map numSymbols).foldl min 5,first,best.length,forced]

def dot (a x : Nat) : Nat :=
  (List.range 8).foldl (fun b i => b ^^^ (((x &&& a) >>> i) % 2)) 0

def output (rows : List Nat) (x : Nat) : Nat :=
  rows.foldl (fun y a => 2*y + dot a x) 0

def gainCase (seed : Nat) : List Nat :=
  let rows := (List.range 12).map (fun i =>
    (((i+5)*(i+seed+7)*47993 ^^^ (seed*34571 + i*i*839)) / 256) % 256)
  let a := rows.take 3
  let f := (rows.drop 3).take 3
  let l := (rows.drop 6).take 2
  let xs := List.range 256
  let prior := xs.filter (fun x => output a x == output a seed)
  let post := prior.filter (fun x => output l x == output l seed)
  -- Six equations per frame. The two nuisance columns are 43 and
  -- 28 (first row is bit 5). Enumerate all four nuisance choices.
  let nuisance := [0,43,28,43 ^^^ 28]
  let image₀ := rows.take 6
  let image₁ := rows.drop 6
  let rhs₀ := output image₀ seed ^^^ 43
  let rhs₁ := output image₁ seed ^^^ 28 ^^^ (seed%2)
  let p := xs.filter (fun x => nuisance.contains (output image₀ x ^^^ rhs₀))
  let q := p.filter (fun x => nuisance.contains (output image₁ x ^^^ rhs₁))
  [seed, (xs.map (output a)).eraseDups.length, (xs.map (output (a++l))).eraseDups.length,
   (prior.map (output f)).eraseDups.length, (post.map (output f)).eraseDups.length,
   rhs₀, rhs₁, p.length, q.length, if q.length == 1 then q.headD 256 else 256]

end Qristal.Replay

def main : IO Unit := do
  for seed in List.range 96 do
    IO.println (String.intercalate " " (("rs" : String) :: (Qristal.Replay.outcomes seed).map toString))
    IO.println (String.intercalate " " (("gain" : String) :: (Qristal.Replay.gainCase seed).map toString))
