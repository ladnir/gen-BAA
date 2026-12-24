# Matched transpose measurements

For each of the six cases in the forward comparison figure, this experiment
times the transpose map from `n = 2^21` field symbols to `k = 2^20` symbols
over `p = 2^128 − 159`. It measures a single compression call. Noise
sampling, setup and the rest of a correlation generator are outside its scope.

## Reproduce

Work in this directory. Use Python 3.10 or newer to check the CSV and report
the median and range of the six process medians for each implementation.

```sh
python3 run.py samples.csv
```

The first build step extracts the shared arithmetic and forward encoder
from the archived source, stopping before its command-line entry point.
The build and checks leave the forward benchmark files untouched.

```sh
set -eu
d=$(mktemp -d)
sed '/^int main(/,$d' ../encode.cpp > "$d/forward.hpp"
g++ -std=c++20 -march=native -Wall -Wextra -O3 -DNDEBUG \
    -I"$d" transpose.cpp -o "$d/transpose"
"$d/transpose" check
g++ -std=c++20 -march=native -O1 -g -fno-omit-frame-pointer \
    -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie \
    -I"$d" transpose.cpp -o "$d/check-transpose"
"$d/check-transpose" check
python3 run.py "$d/repeat.csv" --run "$d/transpose" --cpu 2
```

Both builds require GCC, Boost headers and AVX2 support. The measurement
host used Ubuntu 24.04.2 on WSL2, Linux 6.6.87.1-microsoft-standard-WSL2,
an Intel Core i9-14900HX, GCC 13.3.0, Boost 1.83 and Python 3.12.3. Linux
affinity selected logical CPU 2. Frequency and physical core allocation
remained under Windows control.

## Computation

Write the forward encoder as `E = A2 P2 A1 P1 B`. Setup inverts the two
permutations and shifts the feedback arrays. The timed code applies
`A2^T` to contiguous input, gathers through `P2^T` while applying `A1^T`,
then gathers through `P1^T` while applying `B^T` to four blocks at a time.
Each gather prefetches 256 positions ahead. Both reverse scans process
groups of 16 positions. The implementation retains the length-n input,
uses two length-n intermediate buffers and writes a length-k result.

For a weighted input followed by a prefix sum, the transpose forms suffix
sums and multiplies each resulting symbol by its original input scaling.
For a width-w feedback pass, output `i` in the reverse traversal adds
`a[i+j,j] * state[i+j]` for all available offsets `j`. The endpoint states
are zero. Each inverse permutation entry in the second scan carries its
feedback coefficients in the same layout as the forward code. The first
scan stores each shifted coefficient minus one in a 16-bit slot.

The Newton transpose traverses the finite-difference additions in reverse
order, contributing the adjoint of each sum to both of its inputs. The
subset-sum matrix is a systematic copy followed by a symmetric incidence
matrix H, so the transpose maps the two input halves of each block to
`u + H v`. Both local transforms use the same four-lane deferred-carry
arithmetic as the forward code.

## Checks and experimental design

The release and sanitizer builds each check all six cases on four small
lengths with random and boundary values. The reference uses the original
forward permutation and tap arrays, propagates adjoints to earlier
positions, scatters into input order and evaluates the local transpose
directly using binomial coefficients or binary dot products. Boost
256-bit arithmetic handles every reference operation. Each measurement
process compares the complete length-k result to the reference before
warmup and again after timing. It also checks the full inner-product
identity `<E x,z> = <x,E^T z>` over the prime field before warmup.

The six seeds reproduce the corresponding [forward fixtures](../README.md)
including both permutations and all coefficients. The input vector z uses
SplitMix64 with tag 5 and is identical across cases within each seed. These
fixtures support reproducible measurement only.

The 36 processes run serially. The case order reverses within each pair of
seeds and rotates between pairs so each case occupies each position once.
After the checks and two warmups, each process records 31 durations with
the C++ steady clock. The 1116 durations in the CSV include all reverse
passes and output writes. The timer excludes setup, allocation, the
reference, the forward call, validation and digests. Caches are left
intact. Forward and transpose were separate campaigns. For comparisons
to the scaled control, use the timings within the relevant campaign.

## Recorded results

Every full-size reference and inner-product check passed. Times are in
milliseconds. The range spans the six process medians.

| Case | Median | Range |
| --- | ---: | ---: |
| Full input scalings | 51.636 | 48.718–55.746 |
| Width 1, q = 64 | 32.602 | 30.456–34.545 |
| Newton, plain | 24.788 | 24.488–28.003 |
| Subset sum, plain | 26.042 | 23.920–27.291 |
| Width 2, q = 2048 | 35.815 | 34.184–38.263 |
| Width 4, q = 65536 | 46.919 | 44.924–48.185 |

The ratio of the width-one q = 64 median to the scaled median was 0.631.
Within seeds the ratios ranged from 0.607 to 0.670. The corresponding
width-four ratios ranged from 0.820 to 0.988. The two plain encoders
exchanged order across seeds.

SHA-256 of the measured source and data with LF line endings

```text
d05c3e29c66abbc7996d7353f70ced9fe967eefef8d49e7b0fda4f0c4b3bf4bb  ../encode.cpp
a2d25b2774d087a9d0274598b0e7db675603c7893dbfada68078d1551a9b2551  transpose.cpp
9dee0decfa57bf64fe18d4ff6b4f16b8566cd32cc5723baed57d1438bb7b2df7  run.py
a7059ae31981076118be6c6a3d831d0f111d225136b0fe713ade03b66ee0e212  samples.csv
```
