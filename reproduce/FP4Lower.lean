/-
A finite integer proof for an arbitrary common subtraction table.
All marks may be anywhere in ℤ². No bounding square or positivity of coordinates.
The residue correlation of (1,1,0,-1,-1) replaces complex exponentials.
-/
import Std
set_option maxRecDepth 8192
set_option maxHeartbeats 8000000
namespace FP4Lower

abbrev Point := Int × Int
def D : List Int := [-12,-8,-6,-4,-3,-2,-1,0,1,2,3,4,6,8,12]
def targets : List Point := D.flatMap (fun x => D.map (fun y => (x,y)))
def sub (p q : Point) : Point := (p.1-q.1, p.2-q.2)
def pairs (A : List Point) := A.flatMap (fun p => A.map (sub p))

def total (f : Point → Int) : List Point → Int
  | [] => 0
  | x :: xs => f x + total f xs

def cost (d : Int) : Int :=
  if d = 0 then 0 else if d = 1 ∨ d = 4 then 3 else 7
def weight (p : Point) := cost (p.1 % 5)

theorem weight_nonneg (p : Point) : 0 ≤ weight p := by
  unfold weight cost
  split <;> (try split) <;> decide

theorem total_nonneg (xs : List Point) : 0 ≤ total weight xs := by
  induction xs with
  | nil => exact Int.le_refl 0
  | cons p _ ih => exact Int.add_nonneg (weight_nonneg p) ih

theorem total_perm (f : Point → Int) {xs ys : List Point} (h : xs.Perm ys) :
    total f xs = total f ys := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [total, ih]
  | swap => simp only [total]; omega
  | trans _ _ left right => exact left.trans right

theorem sub_bound {xs ys : List Point} (nd : xs.Nodup)
    (h : ∀ p ∈ xs, p ∈ ys) : total weight xs ≤ total weight ys := by
  letI : BEq Point := instBEqOfDecidableEq
  induction xs generalizing ys with
  | nil => exact total_nonneg ys
  | cons p ps ih =>
    obtain ⟨hp, ht⟩ := List.nodup_cons.mp nd
    have e := List.perm_cons_erase (h p (by simp))
    have step : total weight ps ≤ total weight (ys.erase p) := by
      apply ih ht
      intro q hq
      have ne : q ≠ p := by intro eq; apply hp; exact eq ▸ hq
      exact (List.mem_erase_of_ne ne).mpr (h q (by simp [hq]))
    rw [total_perm weight e]
    exact Int.add_le_add (Int.le_refl _) step

theorem total_append (f : Point → Int) (xs ys : List Point) :
    total f (xs ++ ys) = total f xs + total f ys := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih => simp only [List.cons_append, total, ih]; omega

theorem total_map (f g) (xs : List Point) :
    total f (xs.map g) = total (fun x => f (g x)) xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp only [List.map_cons, total, ih]

theorem total_flatMap (f) (g : Point → List Point) (xs : List Point) :
    total f (xs.flatMap g) = total (fun x => total f (g x)) xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp only [List.flatMap_cons, total_append, total, ih]

theorem total_const (c : Int) (xs : List Point) :
    total (fun _ => c) xs = c * xs.length := by
  induction xs with
  | nil => simp [total]
  | cons _ _ ih =>
    simp only [total, ih, List.length_cons, Int.ofNat_succ, Int.mul_add, Int.mul_one]
    omega

theorem total_sub (f g : Point → Int) (xs : List Point) :
    total (fun p => f p - g p) xs = total f xs - total g xs := by
  induction xs with
  | nil => simp [total]
  | cons _ _ ih => simp only [total, ih]; omega

theorem total_lmul (c : Int) (f : Point → Int) (xs : List Point) :
    total (fun p => c * f p) xs = c * total f xs := by
  induction xs with
  | nil => simp [total]
  | cons _ _ ih => simp only [total, ih, Int.mul_add]

theorem total_rmul (f : Point → Int) (c : Int) (xs : List Point) :
    total (fun p => f p * c) xs = total f xs * c := by
  induction xs with
  | nil => simp [total]
  | cons _ _ ih => simp only [total, ih, Int.add_mul]

def residue (p : Point) : Fin 5 := ⟨(p.1 % 5).toNat, by omega⟩
def entry (k : Nat) (i : Fin 5) : Int :=
  (#[1,1,0,-1,-1] : Array Int).getD ((k+i.val)%5) 0
def phi (k : Nat) (p : Point) := entry k (residue p)

theorem five : ∀ i j : Fin 5, cost (((i.val:Int) - j.val) % 5) =
    4 - entry 0 i * entry 0 j - entry 1 i * entry 1 j -
    entry 2 i * entry 2 j - entry 3 i * entry 3 j - entry 4 i * entry 4 j := by
  decide +kernel

theorem decompose (p q : Point) : weight (sub p q) =
    4 - phi 0 p * phi 0 q - phi 1 p * phi 1 q -
    phi 2 p * phi 2 q - phi 3 p * phi 3 q - phi 4 p * phi 4 q := by
  have hd (x : Point) : ((residue x).val:Int) = x.1 % 5 := by
    unfold residue
    simp only
    omega
  unfold phi
  rw [← five, hd, hd, ← Int.sub_emod]
  rfl

theorem sq (a : Int) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Int.mul_nonneg h h
  · have hh : a ≤ 0 := by omega
    exact Int.mul_nonneg_of_nonpos_of_nonpos hh hh

theorem energy (A : List Point) :
    total weight (pairs A) ≤ 4 * (A.length:Int) * A.length := by
  rw [pairs, total_flatMap]
  simp only [total_map, decompose, total_sub, total_lmul, total_rmul, total_const]
  have h0 := sq (total (phi 0) A)
  have h1 := sq (total (phi 1) A)
  have h2 := sq (total (phi 2) A)
  have h3 := sq (total (phi 3) A)
  have h4 := sq (total (phi 4) A)
  simp only [Int.mul_assoc]
  omega

theorem target_weight : total weight targets = 1110 := by decide +kernel

theorem unique_targets : targets.Nodup := by decide +kernel

theorem lower (A : List Point)
    (h : ∀ x ∈ D, ∀ y ∈ D, ∃ p ∈ A, ∃ q ∈ A, sub p q = (x,y)) :
    17 ≤ A.length := by
  have inc : ∀ p ∈ targets, p ∈ pairs A := by
    intro p hp
    obtain ⟨x, hx, xs⟩ := List.mem_flatMap.mp hp
    obtain ⟨y, hy, eq⟩ := List.mem_map.mp xs
    obtain ⟨p', hp', q', hq', v⟩ := h x hx y hy
    exact List.mem_flatMap.mpr ⟨p', hp', List.mem_map.mpr ⟨q', hq', v.trans eq⟩⟩
  have lb := sub_bound unique_targets inc
  rw [target_weight] at lb
  have upper := energy A
  by_cases le : (A.length : Int) ≤ 16
  · have small := Int.mul_le_mul (Int.mul_le_mul_of_nonneg_left le (show (0:Int) ≤ 4 by decide))
      le (by omega) (by decide)
    omega
  · omega

#print axioms lower
end FP4Lower
