# Finite distance certificates for wider scans

The certificates in this directory cover both wide rows of the paper. The
Newton precode has local parameters [16,8,9]. Both scans use independent
permutations, with independent coefficients uniform on 1 through q.
The length is 2,097,152 and the forbidden final weight is e.

## Verify the saved certificates

From the repository root, use Python 3.10 or later. Only the Python
standard library and the two JSON files are needed.

```sh
python3 field-universality/paper/wide/verify.py
python3 field-universality/paper/wide/test_verify.py
```

An optional argument `2` or `4` selects a single width for `verify.py`.
The verifier uses explicit checks that remain active under `python -O`.
It reports the following upper bounds, rounded upward in base two.

| Width | q | e | Sparse intervals | Dense leaves | log₂ sparse | log₂ dense | log₂ total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2048 | 829633 | 346 | 128 | −88.421802946447 | −110.773553251342 | −88.421802676904 |
| 4 | 65536 | 901502 | 354 | 129 | −86.194037902358 | −107.850708050923 | −86.194037465975 |

Thus the lower bounds on the minimum distance are 829634 and 901503
except with probabilities below $2^{-88.42}$ and $2^{-86.19}$, respectively.
The tests enumerate small examples of rank transitions over the field
of order five, expand the sparse polynomial independently, compare
binomial bounds to exact values, and check rejection of malformed data.
The numerical check assumes the paper's scan and composition lemmas.

## What the verifier reconstructs

* The width selects q and e in the verifier. Each `sparse` tree covers
  intermediate weights h from 1 through n at a fixed source weight s.
  The verifier derives every required s below 32 by differentiating the
  source polynomial raised to the block count. The `dense` tree starts
  with 32 ≤ s ≤ n and 1 ≤ h ≤ n. Both cases have (w+1)e ≥ n.
* Each internal node `[axis, cut, left, right]` divides its integer box
  at the given s or h. The left child includes the cut. The right child
  starts one integer later. A null child is permitted only if its entire
  box violates s ≤ (w+1)h.
* Each leaf stores `[tau, z, scan1, scan2]`, with each scan specified by
  `[x, y, v0, ...]`. Decimal strings denote exact rationals. The empty
  feedback state has value 1. Remaining entries follow increasing mask
  order with the newest position in bit zero, then increasing rank.
  The verifier checks positivity, rank order, τ ≥ 1 and y₂ ≤ 1.
* For each scan, the verifier applies the rank-mask operator T with rank
  closure and derives λ = maxᵢ T(v)ᵢ/vᵢ. It uses a = 16 final iterations
  for sparse weights and a = 0 otherwise. The scan factor equals
  $\lambda^{n-a}\max_i T^a(\mathbf{1})_i/v_i$. All of these comparisons and ratios use
  rational arithmetic. The source factor is the exact coefficient
  $F_s(\tau)/\tau$ in the sparse range and $Q_8(z,\tau)^{n/16}/(\tau z^s)$ otherwise.
* For fixed witnesses the only nonlinear dependence of the log bound
  on s and h comes from the two negative log binomials. Their successive
  differences log((j+1)/(n−j)) increase. Linearly interpolating the exact
  integer values gives a convex function. Checking the vertices of the
  box clipped to s ≤ (w+1)h therefore suffices. At fractional vertices
  the verifier interpolates upper bounds on the neighboring integer
  values. These upper bounds need no convexity property themselves.
  It uses exact binomials when min(j,n−j) < 512 and otherwise the paper's
  Chebyshev bound with σ equal to the ceiling of √(j(n−j)/n).
* The charge multiplies the largest vertex bound by the number of
  integer points in the entire box before clipping. Arithmetic on logs
  uses 65 significant decimal digits with upward rounding. Python's
  correctly rounded `Decimal.ln` and `Decimal.exp` use nearest rounding,
  so each result is increased by one representable step. Natural log
  charges below −140 are increased to −140 before exponentiation.
  The verifier adds all upper bounds and checks the total against the
  paper's truncated exponent.

## Optional search

The saved witnesses were obtained with Linux, GCC, Python 3.12.3,
NumPy 1.26.4 and SciPy 1.11.4. To search again from this directory,
use the following commands.

```sh
g++ -O3 -std=c++17 -fPIC -shared -o search.so search.cpp
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 generate.py 2
python3 generate.py 4
```

The search uses power iteration and shifted inverse iteration to choose
positive scan vectors. It evaluates the markers near a representative
profile using L-BFGS-B and Nelder–Mead. When a candidate fails to cover a
rectangle, the search subdivides along the axis with greater estimated
log-binomial curvature. Floating-point search may select different
witnesses on different machines. The search verifies its candidates
and writes `candidate-w2.json` and `candidate-w4.json`, leaving the
published files untouched. The independent verifier has no dependency
on the search program, numerical optimizer or shared library.
