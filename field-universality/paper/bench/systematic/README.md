# What changes when the scaled encoder uses systematic Reed–Solomon?

This run compares three encoders at the 30% distance target. All use the
same 128-bit prime, dimension, seeds, permutations and scan implementations
as the [forward](../README.md) and [transpose](../transpose/README.md)
experiments. The systematic and Newton blocks both have parameters
[16,8,9]. The measured time includes the block and both passes, except
for the two cases marked `b-`, which time just the forward block map.

| Case suffix | Block | Two passes |
| --- | --- | --- |
| `rs` | Systematic Reed–Solomon | Full-field input scalings and prefix sums |
| `scaled` | Extended Reed–Solomon in the Newton basis | Same full-field scalings and prefix sums |
| `q64` | Same Newton block | Width one with coefficients in 1 through 64 |

For `rs` we use the earlier evaluation points 1 through 16 in the prime
field. We copy the first eight values, form the backward differences at 8,
then evaluate points 9 through 16. The code factors the signs out of the
difference triangle. It uses 28 additions to form the triangle and 56 to
advance, plus four sign changes. SIMD lanes defer carries until the output.
The transpose reverses these operations. Both directions are checked against
an independent dense Lagrange matrix and 256-bit modular arithmetic. The
transpose also checks the inner product identity. The archived Newton input
and output checksums must match for each full encoder and seed.

## Replay

From this directory, use `python3 -B run.py samples.csv` to summarize the
archived data. To repeat the measurements on Linux with GCC and Boost, run
the following commands. The temporary headers reuse the measured sources
up to their command-line entry points.

```sh
set -eu
d=$(mktemp -d)
sed '/^int main(/,$d' ../encode.cpp > "$d/forward.hpp"
sed '/^int main(/,$d' ../transpose/transpose.cpp > "$d/reverse.hpp"
g++ -std=c++20 -march=native -Wall -Wextra -O3 -DNDEBUG \
    -I"$d" systematic.cpp -o "$d/compare"
"$d/compare" check
g++ -std=c++20 -march=native -O1 -g -fno-omit-frame-pointer \
    -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie \
    -I"$d" systematic.cpp -o "$d/check"
"$d/check" check
python3 -B run.py "$d/repeat.csv" --run "$d/compare" --cpu 2
```

The archived run used the same i9-14900HX, WSL2, GCC 13.3.0 and logical
CPU 2 as the main experiments. Both builds passed 64 checks. For each of
six seeds the six complete cases (`f-` forward and `t-` transpose) run in
a balanced order. The two local cases follow in alternating order. Each
process records 31 calls after validation and two warmups. The aggregate
is the median of six process medians. Setup and reference evaluation are
excluded. Compare medians within this CSV since the machine's frequency
and physical core assignment can vary between runs.

Against `rs`, `q64` reduced forward and transpose medians by 27.9% and
36.0%. Against `scaled` the reductions were 25.3% and 34.6%. Both
comparisons use the same six seeds in this run. The original figure and
timing tables retain the measurements from their respective experiments.

## Earlier implementation check

The earlier paper timed compression over GF(2^128) using Windows and
Feistel permutations. We ran the original libOTe Release executable six
times separately with `-bench -chosenBAA -code rs8 -n 2097152 -threads 1 -t 31`.
The process medians in ms were 35.989, 32.739, 33.388, 33.264, 33.734 and
34.627. All six reported checksum 10194814135127427955. Their median was
33.561 ms, close to the reported 33.633 ms. No prime-field ratio uses
either of these times.

SHA-256 of the measured source and data with LF line endings

```text
d05c3e29c66abbc7996d7353f70ced9fe967eefef8d49e7b0fda4f0c4b3bf4bb  ../encode.cpp
a2d25b2774d087a9d0274598b0e7db675603c7893dbfada68078d1551a9b2551  ../transpose/transpose.cpp
757d53b5973b741d6eeffcf2d3a741b155434890fb1785afba148b389a556bff  systematic.cpp
c41c42d91938207fda7495f589e15837122b2b80000173fda81ef5f92d1de4f8  run.py
06ea2f8083b1a8bfa22307fd4a3640f04e1ee8d44ed87d69f28bd057815f8577  samples.csv
```
