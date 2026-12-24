# Matched forward encoding over the 128-bit prime field

The experiment fixes `p = 2^128 − 159`, `k = 2^20`, `n = 2^21`, two
permutations and the complete second scan as output. The measured operation
maps `k` field symbols to `n` symbols. The latencies concern this forward map
only. They exclude setup and give no estimate for a transpose or a full PCG.

## Reproduce

Use this directory as the working directory. Python 3.10 or later suffices to
check the recorded CSV, tabulate the six process medians per case, and print
the aggregate median, range and ratios to the scaled control.

```sh
python3 run.py samples.csv
```

Run `python3 -B comparison.py` to compare the six-row figure with the archived
samples. Add `--write` to regenerate `comparison.tex`. The generator computes
the timing columns and whiskers from the CSV. It takes the six theoretical
distance bounds separately from the `ROWS` entries in `comparison.py`. The
manuscript loads TikZ and includes this file directly.

The archived run used an Intel Core i9-14900HX under Ubuntu 24.04.2 on WSL2
(Linux 6.6.87.1-microsoft-standard-WSL2), GCC 13.3.0, Boost 1.83 headers and
Python 3.12.3. Linux affinity selected logical CPU 2. The Windows host
controlled processor placement and frequency. No fixed frequency or exclusive
physical core is assumed.

Run the following in a Linux shell on an AVX2-capable x86-64 machine with
GCC, Boost headers and Python. Select another allowed logical CPU if necessary.
The collector creates a new CSV and refuses to overwrite existing data.

```sh
set -eu
d=$(mktemp -d)
g++ -std=c++20 -march=native -Wall -Wextra -O3 -DNDEBUG encode.cpp -o "$d/encode"
"$d/encode" check
g++ -std=c++20 -march=native -O1 -g -fno-omit-frame-pointer \
    -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie encode.cpp -o "$d/check"
"$d/check" check
python3 run.py "$d/repeat.csv" --run "$d/encode" --cpu 2
```

Both checks passed for the archived run. The checks cover 81 boundary products
and 112 encodings across 14 implementations, four small lengths, random inputs
and inputs set to `p-1` with maximal coefficients. Every process in the
full-size experiment also compared every output symbol before warmup and
after timing with a separate implementation using dense local matrices,
direct scalar recurrences and Boost 256-bit modular arithmetic. The reference
reads the same permutation and coefficient arrays. The largest full product
plus a field element fits 256 bits. The reference for the subset-sum precode
selects inputs by the binary dot product. The Newton reference builds
binomial coefficients by Pascal's identity.

## Cases

| CSV case | Precode | Scan applied twice, each time after a fresh permutation |
| --- | --- | --- |
| `scaled` | Newton | Full nonzero field scaling of each permuted input, then prefix sum |
| `subset` | Subset sum | Plain prefix sum |
| `newton` | Newton | Plain prefix sum |
| `double` | Newton | Width one, coefficient 1 or 2, masked addition |
| `q2` through `q256` | Newton | Width one, integer multiplication, powers of two for the alphabet size |
| `w2` | Newton | Width two, alphabet size 2048 |
| `w4` | Newton | Width four, alphabet size 65536 |

The scaled control implements the chosen-block scan formula on exactly the
same extended Reed–Solomon precode as the Newton rows. It draws one nonzero
128-bit field element per position per round. This is a fresh implementation
of that baseline over the prime field. The earlier binary-extension-field
timings describe a different arithmetic backend.

Every local pass evaluates four blocks at once with three limbs of widths
43, 43 and 42 bits and deferred carries. The Newton pass uses 77 additions
per block and the subset-sum pass uses 19. Each scan gathers groups of 16
permuted inputs with a prefetch lead of 256 positions and writes in order.
Plain and scaled scans retain a wide running sum and reduce each output. The
scaled kernel forms all four 64-by-64 partial products and folds by 159.
Small multipliers act on both 64-bit limbs. The two `q=2` implementations use
the same coefficients, and the collector checks their output digests agree.

Two length-`n` buffers and the retained input take 80 MiB. Each pass stores
one 32-bit index per position, packing the coefficient minus one into the
upper bits for small width-one scans. Widths two and four use one additional
16-bit word per coefficient. The scaled control adds one 128-bit field
element per position. Total encoding payloads are 96 MiB at width one with
plain or small coefficients, 112 MiB at width two, 128 MiB at width four
and 160 MiB for the scaled control. These sizes exclude the validation
reference, setup temporaries, stack and allocation overhead.

## Sampling and timing

The 84 serial processes use six seeds and 14 cases. The case order rotates
by five places between seed pairs and reverses within each pair. Each seed
fixes the input and both permutations across cases. SplitMix64 generates
the fixtures from separate initial states `(seed << 16) + tag`, with tags
0 for the input, 1 and 2 for the permutations, and 3 and 4 for coefficients.
Fisher–Yates uses rejection sampling for bounded draws. The small coefficient
arrays include unused boundary slots, which multiply zero initial states.
The pseudorandom fixtures serve only to reproduce the timings. The distance
theorems assume the stated ideal setup distributions.

Each process makes one validation call and two warmups, then records 31 wall
times using the C++ steady clock, for 2604 timed encodes in total. Buffers
are reused, pages have been touched, and caches are left intact. The timer
includes the local pass, both permuted scans and the final output writes.
It excludes fixture generation, allocation, reference evaluation, equality
checks and digests. All 31 durations in nanoseconds are retained in each
row of `samples.csv` in execution order. The two digests are 64-bit diagnostic
checksums. They supplement the full comparisons. The aggregate latency is
the median of the six within-process medians. The range of those six values
describes observed variation across runs.

## Recorded results

At width one with 64 coefficient choices, the median was 30.653 ms versus
43.684 ms for the scaled control. The ratio of the two medians was 0.702,
and the six within-seed ratios ranged from 0.642 to 0.836. The alphabet
size changes the setup data in the width-one multiplication kernel. All
eight alphabet sizes use the same compiled loop, with overlapping ranges
of process medians. The plain Newton and subset-sum medians were 27.827
and 26.129 ms, respectively. The subset-sum encoder took longer on one of
the six seeds. The two scans and memory traffic remain substantial even
when the precode saves arithmetic.

SHA-256 of the measured source and data with LF line endings

```text
d05c3e29c66abbc7996d7353f70ced9fe967eefef8d49e7b0fda4f0c4b3bf4bb  encode.cpp
289b2f760b6af18f263b7929e7532f1478560cb4d92a5050bc4ee66fbd7177ad  run.py
05d74952bde0366f19aa5d66012a0b8712dff64d8aa70eabcd7c466103b7b92b  samples.csv
```
