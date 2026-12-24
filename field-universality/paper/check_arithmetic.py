"""Independent arithmetic checks for the addition-only manuscript (Python 3.10+).

No third-party packages, saved witnesses or benchmark logs are required. Run
    python field-universality/paper/check_arithmetic.py
from the repository root. The checks use the local LaTeX tables and recompute
the circuits, shortening catalog, sparse sums and stated combinatorial bounds.
They do not verify dense covers, timings, or the proofs of the inequalities.
"""

from collections import Counter
from fractions import Fraction as F
from math import comb, isqrt, log2, prod
from pathlib import Path
import re
from runpy import run_path

HERE = Path(__file__).resolve().parent
P = 2**128 - 159
N = 2**21
FOUR_CASES = [
    (32, 209715, "24.85"), (40, 230896, "44.11"), (64, 251658, "45.65"),
    (128, 277872, "47.87"), (256, 288358, "50.24"), (512, 298844, "52.46"),
    (1024, 301989, "54.72"), (2048, 304087, "56.90"), (2048, 230896, "58.45"),
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tex_rows(filename, label=None):
    source = (HERE / filename).read_text(encoding="utf-8")
    if label:
        source = source.split(r"\label{" + label + "}", 1)[1]
    for row in source.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0].split(r"\\"):
        if "&" in row:
            yield [cell.strip(" \t\r\n$") for cell in row.split("&")]


def verify_distances():
    # The integer lower bound must be the strict successor of the printed target.
    points = {}
    for file, width_one in (("width-one-results-table.tex", True),
                            ("wider-results-table.tex", False)):
        for row in tex_rows(file):
            w, q, d, pct, *_ = ["1", *row] if width_one else row
            target = F(pct.removeprefix(">").removesuffix(r"\%"))
            key = int(w), int(q)
            require(key not in points and int(d) == 1 + N * target // 100,
                    f"Distance target or duplicate row at {key}")
            points[key] = int(d)
    expected = {(1, 2**i) for i in range(9)} | {(2, 2048), (4, 65536)}
    require(points.keys() == expected, "Missing or unexpected Newton rows")
    require(263403 == 1 + N * F("12.56") // 100, "Subset-sum distance target")
    # For each displayed profile, find the smallest admissible number b
    # of row groups rather than reusing the manuscript's proposed b.
    groups = N // 16
    ceilings = {}
    for row in tex_rows("width-coefficient-tradeoff.tex", "sec:group-ceiling"):
        profile, degree, distance, pct = row
        delta = prod(1 + int(j) for j in re.findall(r"\d+", profile))
        require(int(degree) == delta, f"Group count for {profile}")
        lo, hi = delta, groups
        while lo < hi:
            b = (lo + hi) // 2
            if 2 * comb(b - 1, delta - 1) > comb(groups - 1, delta - 1):
                hi = b
            else:
                lo = b + 1
        d = 8 * lo + 1
        rounded = (d * 10**6 + N - 1) // N
        require(d == int(distance) and 10000 * F(pct.removesuffix(r"\%")) == rounded,
                f"Ceiling or upward rounding for {profile}")
        ceilings[delta] = d
    require(ceilings.keys() == {4, 6, 8, 9}, "Unexpected ceiling profiles")
    gap = points[4, 65536] - ceilings[4]
    require(gap == 69238 and 1000 * gap > 33 * N, "Width separation")
    print(f"Distance conversions for {len(points)} Newton rows and subset sum passed")
    print(f"Integer ceilings by group count {ceilings}, width gap {gap}")
    return points


def precodes():
    # Symbolic input forms. A gate adds two rows over the integers, hence
    # checking a circuit here establishes the identity over any field.
    def basis(m):
        return [tuple(int(i == j) for i in range(m)) for j in range(m)]

    def add(a, b):
        nonlocal cost
        cost += 1
        return tuple(x + y for x, y in zip(a, b))

    for m, expected in ((4, 15), (8, 77)):
        cost, state, outputs = 0, basis(m), []
        for t in range(2 * m - 1):
            outputs.append(state[0])
            for j in range(min(m - 1, 2 * m - 2 - t)):
                state[j] = add(state[j], state[j + 1])
        target = [tuple(comb(t, j) for j in range(m)) for t in range(2 * m - 1)]
        require(outputs == target and state[-1] == basis(m)[-1] and cost == expected,
                f"Finite differences for {m} inputs")
    require(cost * (N // 16) + 2 * (N - 1) == 14286846, "Newton total")

    # Three pairs involving x_0. The other two pairs r,s occur inside y_4,y_5.
    cost, x = 0, basis(8)
    a, b, c = [add(x[0], x[j]) for j in (1, 2, 3)]
    r, s = add(x[1], x[3]), add(x[5], x[7])
    y = [None] * 8
    y[1] = add(add(b, x[4]), x[6])
    y[2] = add(add(a, x[4]), x[5])
    y[3] = add(add(c, x[4]), x[7])
    y[4], y[5] = add(b, r), add(b, s)
    y[6] = add(add(a, x[6]), x[7])
    y[7] = add(add(c, x[5]), x[6])
    y[0] = add(y[1], add(r, s))
    target = [tuple(int((i & j).bit_count() % 2 == 0) for j in range(8))
              for i in range(8)]
    require(y == target and cost == 19, "Subset-sum circuit")
    require(cost * (N // 16) + 2 * (N - 1) == 6684670, "Subset-sum total")

    for q, expected_sum, maximum in ((2, 1, 1), (40, 205, 8), (2048, 27662, 20)):
        costs = [i.bit_length() + i.bit_count() - 2 for i in range(1, q + 1)]
        require((sum(costs), max(costs)) == (expected_sum, maximum), f"Products q={q}")
    print("Newton gates 15 and 77, subset-sum gates 19, product costs passed")
    return x + y


def catalog(rows):
    """Compute all local ranks over F_p, then retain exactly the closed sets."""
    ranks = [0] * (1 << 16)

    def visit(i, mask, basis):
        if i == len(rows):
            ranks[mask] = len(basis)
            return
        visit(i + 1, mask, basis)
        row = rows[i]
        for j in range(8):
            if not row[j]:
                continue
            if j not in basis:
                inv = pow(row[j], -1, P)
                basis = {**basis, j: [(v * inv) % P for v in row]}
                break
            row = [(u - row[j] * v) % P for u, v in zip(row, basis[j])]
        visit(i + 1, mask | (1 << i), basis)

    visit(0, 0, {})
    result = Counter((16 - mask.bit_count(), 8 - rank)
                     for mask, rank in enumerate(ranks)
                     if all(mask & (1 << i) or ranks[mask | (1 << i)] > rank
                            for i in range(16)))
    printed = {}
    for row in tex_rows("all-one-subset-sum.tex", "tab:subset-source"):
        for weight, polynomial in zip(row[::2], row[1::2]):
            if not weight:
                continue
            for term in polynomial.replace(" ", "").split("+"):
                coeff, tau, degree = term.partition(r"\tau")
                d = int(degree.strip("^{}") or "1") if tau else 0
                printed[int(weight), d] = int(coeff or "1")
    require(result == printed, "Shortening catalog differs from the manuscript")
    print(f"All 65536 zero sets checked, {sum(result.values())} distinct supports")
    return result


def source_counts(poly, length, tau, limit):
    """Coefficients of U(z)^(N/length) via U (U^g)' = g U' U^g."""
    u = [0] * (length + 1)
    for (s, d), c in poly.items():
        u[s] += c * tau**d
    require(u[0] == 1, "Expected unit constant coefficient")
    a, blocks = [1], N // length
    for s in range(1, limit + 1):
        v = sum(u[j] * a[s - j] * ((blocks + 1) * j - s)
                for j in range(1, min(length, s) + 1))
        require(v % s == 0, f"Non-integral source count at {s}")
        a.append(v // s)
    return a


def sqrt_upper(x):
    scale = 10**20
    return F(1 + isqrt(x.numerator * scale**2 // x.denominator), scale)


def below(probability, bits, name):
    """Check probability < 2^(-bits) without floating-point logarithms."""
    # First round the probability up on a fine dyadic grid to bound
    # the size of integer powers for decimal (rational) bit targets.
    a, b = F(bits).as_integer_ratio()
    numerator, denominator = probability.as_integer_ratio()
    upper = ((numerator << 256) + denominator - 1) // denominator
    require(0 <= (upper**b << a) < (1 << (256*b)), f"Missed {name} budget {bits}")


def sparse(counts, e, tau, g, hyper):
    delta, rho = F(e, N), F(e, N - e)
    if hyper:
        L = 1 + sqrt_upper(g * (1 - delta) / delta)
        t = delta * L + g * (1 - delta) / (L - 1)
        require(L * (L - 1) >= g and tau * g == 1, "Hypergeometric parameters")
    else:
        t = rho + sqrt_upper(4 * g * rho)
        require(t > rho and (t - rho)**2 >= 4 * g * rho, "Geometric parameters")
    require(0 < t < 1, "Divergent moment")

    # Collect the open and closed final-run terms at a fixed number c
    # of closed runs. Pascal's identity combines them to give
    # M_s = sum_c binom(N,c) binom(s-c,c) g^c (t/(1-t))^(s-c).
    # Use one denominator for both g and t/(1-t) before summing.
    w = t / (1 - t)
    denom = g.denominator * w.denominator
    G = [(g.numerator * w.denominator)**i for i in range(len(counts))]
    W = [(w.numerator * g.denominator)**i for i in range(len(counts))]
    choose = [comb(N, i) for i in range(len(counts))]
    total = F(0)
    for s in range(1, len(counts)):
        if counts[s]:
            m = sum(choose[c] * comb(s - c, c) * G[c] * W[s - c]
                    for c in range(s // 2 + 1))
            total += F(counts[s] * m, choose[s] * denom**s)
    return total * F(1 if hyper else 2, tau)


def mds(m):
    return {(0, 0): 1, **{(j, j - m): comb(2 * m, j) for j in range(m + 1, 2 * m + 1)}}


def check_scalar_catalogs(sub):
    # Load the proof checker's constants without executing its main program.
    verifier = run_path(str(HERE / "scalar" / "verify.py"))
    for name, poly in (("SUB", sub), ("NEWTON", mds(8))):
        terms = [(s, d, c) for (s, d), c in poly.items() if s]
        require(sorted(terms) == sorted(verifier[name]), f"{name} in scalar verifier")
    print("Both scalar verifier catalogs match the independently computed polynomials")
    return verifier["CASES"]


def check_sparse(sub, points, cases):
    print("Width-one sparse terms, with weighted hypergeometric tails")
    for q, (e, hundredths) in cases.items():
        tau = max(1, q)
        label = f"Newton q={q}" if q else "Subset sum"
        require(e + 1 == (points[1, q] if q else 263403), f"Target mismatch for {label}")
        counts = source_counts(mds(8) if q else sub, 16, tau, 31)
        prob = sparse(counts, e, tau, F(1, tau), True)
        below(prob, F(hundredths, 100), label)
        print(f"{label:15} e={e}  log2(sparse sum) ~ {log2(prob):.9f}")

    print("Additional cross-checks with unweighted or intermediate bounds")
    newton = source_counts(mds(8), 16, 1, 31)
    subset = source_counts(sub, 16, 1, 31)
    # The printed log values are diagnostic only. Each test uses the exact
    # rational probability and integer threshold comparison in below().
    for label, counts, e, hyper, bits in [
            ("Newton", newton, 138412, False, "53.961"),
            ("Newton", newton, 209715, False, "47.91"),
            ("Newton", newton, 224395, False, "46.39"),
            ("Newton q=2", newton, points[1, 2] - 1, True, "45.82"),
            ("Subset sum", subset, 239075, False, "24.26"),
            ("Subset sum", subset, 263402, False, "22.05")]:
        prob = sparse(counts, e, 1, F(1), hyper)
        below(prob, bits, label)
        print(f"{label:15} e={e}  log2(sparse sum) ~ {log2(prob):.9f}")

    print("Four-input sparse terms")
    for q, e, bits in FOUR_CASES:
        tau = 1 if q == 32 else 4 * q
        g = F(1, q) + F(q - 1, q * tau)
        counts = source_counts(mds(4), 8, tau, 128)
        prob = sparse(counts, e, tau, g, False)
        below(prob, bits, f"Four inputs q={q}")
        print(f"Four inputs q={q:4} e={e}  log2(sparse sum) ~ {log2(prob):.9f}")


def supporting_checks():
    # Sufficient conditions of the fixed-prime spacing lemma. Use the
    # rational upper bounds on Euler's number in the printed proof.
    for p, eta, delta, L, euler, target in [
            (3, F(1, 10000), F(49, 250), F(1, 4), 3, F(1, 2)),
            (5, F(1, 60), F(1, 20), F(9, 7), F(11, 4), 1),
            (7, F(1, 16), F(9, 500), F(367, 133), F(11, 4), 1),
            (5, F(1, 100000), F(131, 500), F(3, 22), 3, F(4, 5))]:
        R = 3 / eta
        base = 3 / ((R - 3) * L)
        g_squared = ((p - 1) * euler * R / 3)**2 * base**3
        require(4 * delta * (1 - delta) * (1 + L)**2 <= 1 and R > 6 and
                base < 1 and g_squared < target**2, f"Spacing row {(p, eta)}")
    flat_count = 2**17 * prod(F(2**20 - 2**i, 8 - 2**i) for i in range(3))
    below(flat_count * F(8, 1024**7)**3, "131.39", "Walsh--Hadamard union bound")
    print("Fixed-prime sparse hypotheses and Walsh--Hadamard union bound passed")


if __name__ == "__main__":
    points = verify_distances()
    subset = catalog(precodes())
    cases = check_scalar_catalogs(subset)
    check_sparse(subset, points, cases)
    supporting_checks()
    print("These checks exclude dense profiles, aggregate failure bounds and timings.")
