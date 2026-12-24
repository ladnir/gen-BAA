# Checking the revised addition-only paper

Use the repository root as the working directory unless a command changes it.
The manuscript is [main.tex](main.tex). The numerical claims refer to the
checked-in witnesses. The current and historical experiments have different
machines, implementations and setup-failure bounds.

## Check the current results

Python 3.10 or newer and its standard library suffice for the default run.

```sh
python3 -B field-universality/paper/reproduce_results.py
```

The command checks the following evidence without regenerating files.

- [Circuit and catalog checks](check_arithmetic.py) expand formal basis rows,
  enumerate the subset-sum block's 65,536 zero sets over the benchmark field,
  compare both source polynomials with the scalar verifier, check distance
  conversions and the four deterministic ceilings, and evaluate sparse sums.
- [Width-one proofs](scalar/verify.py) cover both addition-only codes, the
  eight small alphabets and two intermediate Newton bounds. The
  [tests](scalar/test_verify.py) include exhaustive support enumeration
  through length ten and rejection of incomplete covers or invalid markers.
- [Wide proofs](wide/README.md) cover both wider rows using rational
  rank transitions, upward-rounded decimal bounds, and explicit split trees.
- [Four-input proofs](four/verify.py) cover all nine appendix claims
  including two targets at 2,048 coefficient choices.
- The [forward](bench/README.md), [transpose](bench/transpose/README.md)
  and [systematic Reed–Solomon comparison](bench/systematic/README.md)
  measurements have separate schedules, raw samples and commands.
  The runner uses the recorded timings. It checks the source and data hashes,
  recalculates the summaries, and checks the tables, figure and reported
  reductions in median time against both versions of scaled chosen-block BAA.
  For a new measurement follow the corresponding README and save a separate
  CSV. Do not mix host timings or compare paired seeds across campaigns.

The checks assume the probability inequalities proved in the paper.
They certify upper bounds by evaluating explicit witnesses. They do not
claim optimality of the parameter search or formally verify the proofs.

## Replay the supplied archive and fixed-prime calculations

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B field-universality/paper/reproduce_results.py --historical --bulk
```

The expanded replay was tested with CPython 3.12.3, NumPy 1.26.4,
SciPy 1.11.4 and mpmath on Ubuntu 24.04.2. Keep assertions enabled for
the original verifiers. The optional flags are independent.

- `--historical` runs the [original snapshot](../../replay-fc5fb71/ARCHIVE.md)
  from the supplied ZIP, compares the original numerical grid and also
  replays the two archived joint-renewal certificates. The original
  sources, tables and measurements stay separate from the revision.
  The original subset-sum certificate describes a 21-addition circuit.
  The revised 19-addition circuit computes exactly the same local map.
  For the separate four-input campaign the runner checks all 1,302 timings,
  the three stages and their total, the eight source hashes, the paired
  sanitizer and test checksums, and the seven rows of the timing table.
- `--bulk` reconstructs all three fixed-prime covers for the repetition-three
  appendix. This uses the independent ternary checker and the two sign-orbit
  checks in [scripts](../scripts). The runner checks each exponent against
  the upward-rounded value in the paper. Local optimizations of the
  quinary transition and the exploratory width-eight grid are outside the
  proof checks.

## Independently check the earlier four-input outputs

The ZIP lacks a still earlier campaign used for a checksum cross-check at
40 coefficient choices. The [new reference](four/reference.cpp) evaluates
each local polynomial directly and uses 256-bit integers for both passes.
It reproduces the last input of each process, including all 33 increments
of its first symbol. GCC with C++20 and Boost headers suffices.

```sh
d=$(mktemp -d)
g++ -std=c++20 -O2 field-universality/paper/four/reference.cpp -o "$d/reference"
"$d/reference" > "$d/checksums.txt"
python3 -B field-universality/paper/reproduce_results.py --four-reference "$d/checksums.txt"
```

All 42 final 64-bit checksums agreed, including the six at 40 choices.
The archive records one output checksum per process. This check cannot
compare every intermediate encoding or recover the earlier timing run.
The flag can also be combined with `--historical --bulk`.

## How to inspect one scalar certificate

```sh
python3 -B field-universality/paper/scalar/verify.py 64
```

The file `q64.json` corresponds to the width-one Newton row with 64 choices.
The key `0` denotes the subset-sum encoder with one choice, while `1`
denotes the plain Newton encoder. The strings `direct` and `pair` select
the two intermediate results. Each file is a list of rectangles and witnesses

```text
[[s_min, s_max, h_min, h_max], [1/tau, z, [method, omega, u], [method, omega, u]]]
```

Endpoints are inclusive. The checker reads decimal tokens as exact
rationals and sweeps the rectangle edges. The two scans share the rank
marker. Here u = lambda − 1 and omega = xy/(lambda − y). For R = omega u/x,
the reconstruction uses x = omega u/R and y = lambda R/(R+u). The
methods are the two-state operator (`direct`), plain projective pairs
(`pair`), the discounted complete-run bound (`run`), and small-coefficient
pairs with a finite short-gap cutoff (`gap`). The reproduction appendix
specifies how to recover R and how to check a clipped rectangle. The
verifier enforces the direct operator for all Newton rows with q at least
32, and uses q^(3(g+1)) at most 2^45 for a short gap. These choices support
the characteristic corollary.

## Optional witness search

The saved data suffice for the proof. To search for alternate covers use
a scratch copy and run the following from the paper directory.

```sh
cd field-universality/paper
python3 -B scalar/search.py direct pair 0 1 2 4 8 16 32 64 128 256
python3 -B four/generate.py
```

The scalar search uses SciPy to tune a witness at a representative
profile. It first solves for the source tilt z, then minimizes the two
scan costs at a common inverse rank marker. It splits a rectangle when
the proposed witness does not pass its vertex tests. The search writes
`candidate-*.json` alongside the original files. Run the verifier on
any proposed replacement in the scratch copy before using it. Different
optimizers and split choices can change leaf counts. The four-input
generator writes `four/witnesses.json` after checking it. See the
[wide search instructions](wide/README.md) for the C++ helper and its
separate candidate files.

## Compile the paper

Use pdfLaTeX, BibTeX, latexmk, TikZ and the usual TeX Live packages.
The root of this repository provides the LNCS class and bibliography style.

```sh
cd field-universality/paper
TEXINPUTS=.:../..: BSTINPUTS=.:../..: latexmk -pdf -halt-on-error -interaction=nonstopmode main.tex
```

The distributed PDF is [Fast Linear Codes over Large Fields](../../output/pdf/fast-linear-codes.pdf).
