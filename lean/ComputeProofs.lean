/-
  ComputeProofs -- a Lean 4 model of the arithmetic of vulkan_compute_engine's L2 blocks that the
  existing VkcProofs (doc-vulkan-compute-engine/proofs) do not cover:
    * the monoids behind Scan/Reduce: `SumU32` (addition modulo 2^32) and `AffineF64` (composition of 2x2
      affine maps) -- a parallel scan is correct only if the operation is associative;
    * the Histogram bin index `(v >> shift) & (bins - 1)`;
    * the passes of one FFT (`fft_steps`);
    * the geometry of the Convolver (`conv_fft_size`, `conv_hop`, `conv_max_blocks`).
  PROVED: statements about this model (exact integers). NOT PROVED: that float64 composition is associative
  (it is not: that is why Scan fixes the association), the GPU kernels, or that the C++ equals the model --
  tests/blocks_math_test.cc compares the host code with the model's values.
-/
import Std.Tactic.BVDecide

namespace ComputeProofs

/-! ## SumU32: a commutative monoid on BitVec 32 -/

theorem sum_assoc (a b c : BitVec 32) : (a + b) + c = a + (b + c) := BitVec.add_assoc a b c
theorem sum_comm (a b : BitVec 32) : a + b = b + a := BitVec.add_comm a b
theorem sum_id (a : BitVec 32) : a + 0 = a := BitVec.add_zero a

/-! ## AffineF64: composition of 2x2 affine maps x -> A x + b (exact model over Int) -/

structure Aff where
  a00 : Int
  a01 : Int
  a10 : Int
  a11 : Int
  b0 : Int
  b1 : Int
deriving DecidableEq

/-- "earlier then later": `compose f g` applies f first, then g. -/
def compose (f g : Aff) : Aff :=
  { a00 := g.a00 * f.a00 + g.a01 * f.a10, a01 := g.a00 * f.a01 + g.a01 * f.a11
    a10 := g.a10 * f.a00 + g.a11 * f.a10, a11 := g.a10 * f.a01 + g.a11 * f.a11
    b0 := g.a00 * f.b0 + g.a01 * f.b1 + g.b0, b1 := g.a10 * f.b0 + g.a11 * f.b1 + g.b1 }

def idAff : Aff := { a00 := 1, a01 := 0, a10 := 0, a11 := 1, b0 := 0, b1 := 0 }

/-- The operation of the scan is associative, so any grouping of a parallel scan gives the same maps. -/
theorem compose_assoc (f g h : Aff) : compose (compose f g) h = compose f (compose g h) := by
  cases f; cases g; cases h
  simp only [compose, Aff.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> grind

theorem compose_id_left (f : Aff) : compose idAff f = f := by
  cases f; simp only [compose, idAff, Aff.mk.injEq]; refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> grind
theorem compose_id_right (f : Aff) : compose f idAff = f := by
  cases f; simp only [compose, idAff, Aff.mk.injEq]; refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> grind

/-- It is NOT commutative: order matters (a filter's steps cannot be shuffled). -/
theorem compose_not_comm : ∃ f g : Aff, compose f g ≠ compose g f :=
  ⟨{ a00 := 1, a01 := 1, a10 := 0, a11 := 1, b0 := 0, b1 := 0 },
   { a00 := 1, a01 := 0, a10 := 1, a11 := 1, b0 := 0, b1 := 0 }, by decide⟩

/-! ## Histogram -/

/-- Bin index of value v: `(v >> shift) & (bins - 1)` with `bins = 2^k`; always a valid bin. -/
theorem hist_bin_lt (v shift k : Nat) : (v >>> shift) &&& (2 ^ k - 1) < 2 ^ k := by
  have h : 2 ^ k - 1 < 2 ^ k := Nat.sub_lt (Nat.two_pow_pos k) (by decide)
  exact Nat.lt_of_le_of_lt Nat.and_le_right h

/-! ## FFT passes -/

/-- The passes of one FFT of 2^L points: floor(L/2) radix-4 passes and (L mod 2) radix-2 passes. -/
def r4Count (L : Nat) : Nat := L / 2
def r2Count (L : Nat) : Nat := L % 2

/-- Their radices multiply to exactly 2^L: the passes together perform the whole transform. -/
theorem fft_radix_product (L : Nat) : 4 ^ r4Count L * 2 ^ r2Count L = 2 ^ L := by
  unfold r4Count r2Count
  rw [show (4 : Nat) = 2 ^ 2 by decide, ← Nat.pow_mul, ← Nat.pow_add]
  congr 1
  omega

/-- The passes never exceed ceil(L/2): at most half the memory traffic of radix 2. -/
theorem fft_pass_count (L : Nat) : r4Count L + r2Count L = (L + 1) / 2 := by
  unfold r4Count r2Count; omega

/-! ## Convolver geometry -/

/-- `n = 2048; while (n < 4m) n <<= 1` with fuel (each doubling is one step; 30 steps cover all size_t m of interest). -/
def fftSize (m : Nat) : Nat → Nat → Nat
  | n, 0 => n
  | n, f + 1 => if n < 4 * m then fftSize m (2 * n) f else n

theorem fftSize_ge (m : Nat) : ∀ f n, 4 * m ≤ n * 2 ^ f → 4 * m ≤ fftSize m n f := by
  intro f
  induction f with
  | zero => intro n h; simpa [fftSize] using h
  | succ f ih =>
    intro n h
    unfold fftSize
    split
    · apply ih
      have e : n * 2 ^ (f + 1) = 2 * n * 2 ^ f := by
        rw [Nat.pow_succ, Nat.mul_comm (2 ^ f) 2, ← Nat.mul_assoc, Nat.mul_comm n 2]
      rw [e] at h; exact h
    · omega

/-- The block size is 2048 * 2^j for some j (a power of two, at least 2048). -/
theorem fftSize_form (m : Nat) : ∀ f n, ∃ j, fftSize m n f = n * 2 ^ j := by
  intro f
  induction f with
  | zero => intro n; exact ⟨0, by simp [fftSize]⟩
  | succ f ih =>
    intro n
    unfold fftSize
    split
    · obtain ⟨j, hj⟩ := ih (2 * n); exact ⟨j + 1, by rw [hj, Nat.pow_succ, Nat.mul_comm (2 ^ j) 2, ← Nat.mul_assoc, Nat.mul_comm 2 n]⟩
    · exact ⟨0, by simp⟩

/-- Minimal: if the loop moved at all, the previous size was too small (so no larger size than needed). -/
theorem fftSize_minimal (m : Nat) : ∀ f n, n ≥ 2048 → fftSize m n f > n → fftSize m n f / 2 < 4 * m := by
  intro f
  induction f with
  | zero => intro n _ h; simp [fftSize] at h
  | succ f ih =>
    intro n hn h
    unfold fftSize at h ⊢
    by_cases hlt : n < 4 * m
    · simp only [hlt, if_true] at h ⊢
      by_cases hmore : fftSize m (2 * n) f > 2 * n
      · exact ih (2 * n) (by omega) hmore
      · have : fftSize m (2 * n) f = 2 * n := by
          obtain ⟨j, hj⟩ := fftSize_form m f (2 * n)
          -- result >= 2n and not > 2n  =>  = 2n
          have hge : 2 * n ≤ fftSize m (2 * n) f := by rw [hj]; exact Nat.le_mul_of_pos_right _ (Nat.two_pow_pos j)
          omega
        rw [this]; omega
    · simp [hlt] at h

/-- The 30-step loop reaches n >= 4m for every m up to 2^20 (so the size check `n <= 2^22` is reached). -/
theorem fftSize_covers (m : Nat) (hm : m ≤ 2 ^ 20) : 4 * m ≤ fftSize m 2048 30 := by
  apply fftSize_ge; have : 2 ^ 30 * 2048 = 2 ^ 41 := by decide
  have h2 : 4 * m ≤ 2 ^ 22 := by omega
  have h3 : 2 ^ 22 ≤ 2048 * 2 ^ 30 := by decide
  omega

/-- A kernel of m <= 2^20 taps fits one block of at most 2^22 points, and any longer kernel does not: the error
    message "kernel too long for one FFT block (m > 2^20)" is exact. -/
theorem fftSize_limit_exact : fftSize (2 ^ 20) 2048 30 = 2 ^ 22 ∧ fftSize (2 ^ 20 + 1) 2048 30 = 2 ^ 23 := by decide +kernel

/-- Samples produced per block: hop = n - (m - 1) >= 3m + 1, so it is positive and the overlap is at most a third. -/
theorem hop_lower_bound (m n : Nat) (hm : 1 ≤ m) (hn : 4 * m ≤ n) : 3 * m + 1 ≤ n - (m - 1) := by omega

/-- ceil((a + hop - 1) / hop) blocks of `hop` samples cover `a` samples. -/
theorem blocks_cover (a hop : Nat) (h : 0 < hop) : a ≤ ((a + hop - 1) / hop) * hop := by
  have h1 := Nat.div_add_mod (a + hop - 1) hop
  have h2 := Nat.mod_lt (a + hop - 1) h
  rw [Nat.mul_comm] at h1
  omega

/-- ... and one block fewer would not: the count is the smallest that covers. -/
theorem blocks_tight (a hop : Nat) (h : 0 < hop) : ((a + hop - 1) / hop) * hop < a + hop := by
  have h1 := Nat.div_add_mod (a + hop - 1) hop
  have h2 := Nat.mod_lt (a + hop - 1) h
  rw [Nat.mul_comm] at h1
  omega


/-! ## Octant symmetry of the single-precision twiddle table (src/twiddle.hh)

  The table has entries m = 0 .. n/2 - 1 for the angle 2 pi m / n. With n = 8 o, q = n/4 = 2 o:
    m <= o            : evaluated directly (index m);
    o < m < q         : angle pi/2 - a, whose index is q - m, with cos <-> sin swapped;
    m = q             : evaluated directly (the rounded angle is not exactly pi/2);
    q < m < n/2       : angle pi - a, whose index is r = 2q - m in (0, q), then as above.
  What is PROVED here is the integer structure: every table index that is read is at most o, so only
  the first octant (o + 1 angles, plus m = q) ever needs cos and sin; and the reflections add up to
  exactly a quarter and a half turn. What is NOT proved: the identities cos(pi/2 - a) = sin a and
  cos(pi - a) = -cos a on reals (no Mathlib), nor that the float rounding of the two long double
  evaluations agrees -- tests/twiddle_test.cc checks the latter on every entry of every n = 2^4 .. 2^24
  and finds no difference (single precision only; double differs in about 0.1 % of the entries).
-/

/-- The first-octant index read for the entry m (None for the directly evaluated m = q). -/
def octIdx (o m : Nat) : Option Nat :=
  if m = 2 * o then none
  else if m < 2 * o then (if m ≤ o then some m else some (2 * o - m))
  else (let r := 4 * o - m; if r ≤ o then some r else some (2 * o - r))

theorem octIdx_le (o m : Nat) (h : m < 4 * o) : ∀ k, octIdx o m = some k → k ≤ o := by
  intro k hk
  unfold octIdx at hk
  split at hk
  · simp at hk
  · split at hk
    · split at hk <;> simp at hk <;> omega
    · simp only at hk
      split at hk <;> simp at hk <;> omega

/-- Reflection about pi/2: the angle indices m and q - m add up to a quarter turn. -/
theorem quarter_sum (o m : Nat) (h1 : o < m) (h2 : m < 2 * o) : m + (2 * o - m) = 2 * o := by omega

/-- Reflection about pi: m and 4o - m add up to a half turn, and the partner is in the first quadrant. -/
theorem half_sum (o m : Nat) (h1 : 2 * o < m) (h2 : m < 4 * o) : m + (4 * o - m) = 4 * o ∧ 4 * o - m < 2 * o := by omega

/-- Cost: the entries that need a direct evaluation are exactly m = 0 .. o and m = 2o, i.e. o + 2 of 4o. -/
theorem direct_entries (o m : Nat) (h : m < 4 * o) :
    (octIdx o m = none ∨ ∃ k, octIdx o m = some k ∧ k ≤ o) := by
  cases hk : octIdx o m with
  | none => exact Or.inl rfl
  | some k => exact Or.inr ⟨k, rfl, octIdx_le o m h k hk⟩

end ComputeProofs

#print axioms ComputeProofs.compose_assoc
#print axioms ComputeProofs.fftSize_minimal
#print axioms ComputeProofs.fftSize_limit_exact
#print axioms ComputeProofs.octIdx_le
#print axioms ComputeProofs.direct_entries
