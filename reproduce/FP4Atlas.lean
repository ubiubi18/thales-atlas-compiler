/-
Lean 4.16.0, standard library only. Check with lean FP4Atlas.lean.
Doubled E2M1 coordinates and scaled integer E4M3FN activations.
Theorems concern arithmetic values. The proof does not identify signed-zero bits,
model floating-point instructions or formalize the exhaustive 21-point exclusion.
-/
import Std
set_option maxRecDepth 8192
set_option maxHeartbeats 8000000
namespace FP4Atlas

abbrev Point := Int × Int
def sub (p q : Point) : Point := (p.1 - q.1, p.2 - q.2)
def project (p : Point) (x y : Int) : Int := p.1*x + p.2*y

def marks : Array Point := #[
    (0,0), (0,1), (0,3), (0,6), (0,12), (1,0), (3,0), (3,4),
    (4,3), (4,4), (4,5), (4,6), (4,12), (5,4), (6,0), (6,4),
    (6,6), (8,12), (12,0), (12,4), (12,8), (12,12)]

def mark (i : Fin 22) : Point := marks.getD i.val (0,0)

/-- Source-byte-indexed witness. Each pair selects two marks for subtraction. -/
def selector : Array (Fin 22 × Fin 22) := #[
    (0,0), (5,0), (6,5), (6,0), (8,2), (14,0), (17,4), (18,0),
    (0,0), (0,5), (5,6), (0,6), (2,8), (0,14), (4,17), (0,18),
    (1,0), (10,7), (15,8), (7,2), (9,2), (15,2), (19,8), (19,2),
    (1,0), (1,5), (10,15), (1,6), (3,10), (1,14), (10,19), (1,18),
    (2,1), (11,7), (16,9), (16,7), (8,1), (20,16), (20,11), (20,3),
    (2,1), (11,13), (11,15), (3,7), (3,9), (3,15), (11,19), (3,19),
    (2,0), (8,6), (16,8), (7,1), (8,0), (15,1), (20,10), (19,1),
    (2,0), (2,5), (8,14), (2,6), (3,8), (2,14), (8,18), (2,18),
    (7,6), (9,6), (7,5), (7,0), (9,0), (15,0), (20,9), (19,0),
    (7,6), (13,14), (9,14), (7,14), (17,20), (15,18), (9,18), (4,20),
    (3,0), (11,6), (17,16), (11,5), (11,0), (16,0), (17,3), (21,3),
    (3,0), (3,5), (11,14), (3,6), (4,11), (3,14), (11,18), (3,18),
    (12,9), (12,7), (17,15), (17,13), (17,9), (20,14), (21,9), (20,0),
    (12,9), (12,13), (12,15), (4,7), (4,9), (4,15), (12,19), (4,19),
    (4,0), (12,6), (17,14), (12,5), (12,0), (21,14), (17,0), (21,0),
    (4,0), (4,5), (12,14), (4,6), (17,18), (4,14), (12,18), (4,18),
    (0,0), (5,0), (6,5), (6,0), (8,2), (14,0), (17,4), (18,0),
    (0,0), (0,5), (5,6), (0,6), (2,8), (0,14), (4,17), (0,18),
    (0,1), (5,1), (15,10), (6,1), (10,3), (14,1), (19,10), (18,1),
    (0,1), (7,10), (8,15), (2,7), (2,9), (2,15), (8,19), (2,19),
    (1,2), (13,11), (15,11), (7,3), (9,3), (15,3), (19,11), (19,3),
    (1,2), (7,11), (9,16), (7,16), (1,8), (16,20), (11,20), (3,20),
    (0,2), (5,2), (14,8), (6,2), (8,3), (14,2), (18,8), (18,2),
    (0,2), (6,8), (8,16), (1,7), (0,8), (1,15), (10,20), (1,19),
    (6,7), (14,13), (14,9), (14,7), (20,17), (18,15), (18,9), (20,4),
    (6,7), (6,9), (5,7), (0,7), (0,9), (0,15), (9,20), (0,19),
    (0,3), (5,3), (14,11), (6,3), (11,4), (14,3), (18,11), (18,3),
    (0,3), (6,11), (16,17), (5,11), (0,11), (0,16), (3,17), (3,21),
    (9,12), (13,12), (15,12), (7,4), (9,4), (15,4), (19,12), (19,4),
    (9,12), (7,12), (15,17), (13,17), (9,17), (14,20), (9,21), (0,20),
    (0,4), (5,4), (14,12), (6,4), (18,17), (14,4), (18,12), (18,4),
    (0,4), (6,12), (14,17), (5,12), (0,12), (14,21), (0,17), (0,21)]

def pick (b : Fin 256) := selector.getD b.val (0,0)

def e2m1 (c : Nat) : Int :=
  let m := (#[0,1,2,3,4,6,8,12] : Array Int).getD (c % 8) 0
  if c % 16 < 8 then m else -m

def decode (b : Fin 256) : Point := (e2m1 (b.val % 16), e2m1 (b.val / 16))

theorem tableShape : marks.size = 22 ∧ selector.size = 256 ∧ marks.toList.Nodup := by
  decide +kernel

theorem bounded : ∀ i : Fin 22,
    (mark i).1.natAbs ≤ 12 ∧ (mark i).2.natAbs ≤ 12 ∧
    0 ≤ (mark i).1 ∧ 0 ≤ (mark i).2 := by decide +kernel

theorem covers : ∀ b : Fin 256,
    sub (mark (pick b).1) (mark (pick b).2) = decode b := by decide +kernel

theorem projection_identity (b : Fin 256) (x y : Int) :
    project (mark (pick b).1) x y - project (mark (pick b).2) x y =
      project (decode b) x y := by
  rw [← covers b]
  simp only [project, sub, Int.sub_mul]
  omega

/-- The signed 16-lane alternative uses two independent signs and an addition.
    The two zero lanes correspond to x and y separately. -/
def lanes : Array Point := #[
    (0,0), (1,0), (2,0), (3,0), (4,0), (6,0), (8,0), (12,0),
    (0,0), (0,1), (0,2), (0,3), (0,4), (0,6), (0,8), (0,12)]

def first (b : Fin 256) := b.val &&& 7
def second (b : Fin 256) := (b.val >>> 4) ||| 8
def signAt (b : Fin 256) (k : Nat) : Int :=
  if ((b.val >>> k) &&& 1) = 0 then 1 else -1

def signedSum (s t : Int) (p q : Point) : Point :=
  (s*p.1 + t*q.1, s*p.2 + t*q.2)

theorem signed16 : ∀ b : Fin 256,
    first b < 8 ∧ 8 ≤ second b ∧ second b < lanes.size ∧
    signedSum (signAt b 3) (signAt b 7)
      (lanes.getD (first b) (0,0)) (lanes.getD (second b) (0,0)) = decode b := by
  decide +kernel

theorem signed16_projection (b : Fin 256) (x y : Int) :
    signAt b 3 * project (lanes.getD (first b) (0,0)) x y +
    signAt b 7 * project (lanes.getD (second b) (0,0)) x y = project (decode b) x y := by
  rw [← (signed16 b).2.2.2]
  simp only [signedSum, project, Int.mul_add, Int.add_mul, Int.mul_assoc]
  omega

#print axioms signed16_projection

/-- Finite E4M3FN value multiplied by 512, with both zeros mapped to zero.
    The two NaN encodings are excluded in the theorems. -/
def e4m3 (b : Fin 256) : Int :=
  let e := (b.val / 8) % 16
  let f := b.val % 8
  let m : Int := if e = 0 then f else Int.ofNat ((8 + f) * 2^(e-1))
  if b.val < 128 then m else -m

theorem e4_bound : ∀ b : Fin 256, b.val % 128 ≠ 127 → (e4m3 b).natAbs ≤ 229376 := by
  decide +kernel

theorem mark_bound (i : Fin 22) (x y : Int)
    (hx : x.natAbs ≤ 229376) (hy : y.natAbs ≤ 229376) :
    (project (mark i) x y).natAbs ≤ 5505024 := by
  apply Nat.le_trans (Int.natAbs_add_le _ _)
  rw [Int.natAbs_mul, Int.natAbs_mul]
  exact Nat.add_le_add (Nat.mul_le_mul (bounded i).1 hx) (Nat.mul_le_mul (bounded i).2.1 hy)

theorem fits_24_bits (b x y : Fin 256) (hx : x.val % 128 ≠ 127)
    (hy : y.val % 128 ≠ 127) :
    (project (decode b) (e4m3 x) (e4m3 y)).natAbs < 2^24 := by
  rw [← projection_identity]
  apply Nat.lt_of_le_of_lt (Int.natAbs_sub_le _ _)
  have bound := fun i => mark_bound i _ _ (e4_bound x hx) (e4_bound y hy)
  exact Nat.lt_of_le_of_lt (Nat.add_le_add (bound _) (bound _)) (by decide)

#print axioms covers
#print axioms projection_identity
#print axioms fits_24_bits

end FP4Atlas
