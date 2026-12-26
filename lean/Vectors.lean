import ComputeProofs
open ComputeProofs

/-- (m, n, hop) of the Convolver for a list of kernel lengths; n = 0 where m is beyond 2^20 (unsupported). -/
def main : IO Unit := do
  let ms : List Nat := [1, 2, 3, 511, 512, 513, 1000, 1024, 1025, 2048, 4095, 4096, 65536, 100000, 262144, 524288, 1048575, 1048576, 1048577]
  for m in ms do
    let n := fftSize m 2048 30
    let ok := n ≤ 2 ^ 22
    IO.println s!"{m} {if ok then n else 0} {if ok then n - (m - 1) else 0}"
  -- blocks for a few (lx, m) pairs
  for (lx, m) in [(1, 1), (1000, 100), (100000, 4096), (65536, 1025), (3, 2048)] do
    let n := fftSize m 2048 30
    let hop := n - (m - 1)
    IO.println s!"blocks {lx} {m} {(lx + m - 1 + hop - 1) / hop}"
