"""Verify a wide-scan certificate using only the Python standard library."""
import json
import math
import sys
from decimal import Decimal as D, ROUND_CEILING, getcontext
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

getcontext().prec = 65
getcontext().rounding = ROUND_CEILING
N = 2**21
BLOCKS = N // 16
CASES = {2: (2048, 829633), 4: (65536, 901502)}
TARGET = {2: D("-88.42"), 4: D("-86.19")}


def require(condition, why):
    if not condition:
        raise ValueError(why)


def masks(w):
    return [(0, 0)] + [(m, r) for m in range(1, 1 << w)
                       for r in range(1, m.bit_count() + 1)]


def step(w, q, t, x, y, a):
    """Rank-mask operator with bit 0 newest, followed by rank closure."""
    b = {(0, 0): a[0, 0] + x*y*a[1, 1]}
    for mask, r in masks(w)[1:]:
        d = (mask << 1) % (1 << w)
        m = d.bit_count()
        z = a[d, min(r, m)]
        i = a[d+1, min(r, m+1)]
        o = a[d+1, min(r, m)+1]
        c = a[d, min(r-1, m)] if r >= 2 else 0
        zero = y*i + c/t
        ind = y*o + z/t
        dep = ((q**r-1)*zero + z) / q**r
        base = zero if r == mask.bit_count() else max(zero, dep)
        b[mask, r] = max(base + x*max(ind, dep),
                         b[mask, r-1] if r > 1 else 0)
    return b


def scan(w, q, t, branch, sparse):
    x, y, *v = map(F, branch)
    states = masks(w)
    require(len(v) == len(states) and v[0] == 1 and min(v + [x, y]) > 0, "bad scan parameters")
    v = dict(zip(states, v))
    require(all(r <= 1 or v[m, r] >= v[m, r-1] for m, r in states), "unordered ranks")

    lam = max(val/v[k] for k, val in step(w, q, t, x, y, v).items())
    a = dict.fromkeys(states, F(1))
    steps = 16 if sparse else 0
    for _ in range(steps):
        a = step(w, q, t, x, y, a)
    gamma = max(a[k]/v[k] for k in states)
    return x, y, (N-steps)*ln(lam) + ln(gamma)


@lru_cache(None)
def source(s):
    """[z^s] Q_8(z,tau)^(n/16) as integer coefficients by degree in tau."""
    # Differentiate U=Q^BLOCKS and compare coefficients in Q U'=BLOCKS Q' U.
    if s == 0:
        return {0: 1}
    result = {}
    for j in range(9, min(16, s)+1):
        for d, a in source(s-j).items():
            degree = d + j-8
            result[degree] = result.get(degree, 0) + a * math.comb(16, j) * ((BLOCKS+1)*j-s)
    require(all(v % s == 0 and v >= 0 for v in result.values()), "source recurrence failed")
    return {d: v//s for d, v in result.items()}


def ln(f):
    """Upper bound on log of a positive rational.

    Decimal division rounds upward. Decimal ln always rounds to nearest,
    so take the next larger representable decimal to cover that last step.
    """
    return (D(f.numerator) / D(f.denominator)).ln().next_plus()


@lru_cache(None)
def neg_binom(j):
    """Upper bound on -log(binomial(N,j)) at an integer."""
    j = min(j, N-j)
    if j < 512:
        return ln(F(1, math.comb(N, j)))
    # Mode bound by Chebyshev. sigma^2 >= j(N-j)/N.
    sigma = math.isqrt((j*(N-j)-1)//N) + 1
    return (ln(F(16*sigma+4, 3)) + j*ln(F(j, N)) + (N-j)*ln(F(N-j, N)))


def interpolate(j):
    lo = j.numerator // j.denominator
    if j == lo:
        return neg_binom(lo)
    a, b = (j-lo).as_integer_ratio()
    return ((b-a)*neg_binom(lo)+a*neg_binom(lo+1))/b


def vertices(w, box):
    a, b, c, d = box
    k = w+1
    points = {(s, h) for s in (a, b) for h in (c, d) if s <= k*h}
    points |= {(s, F(s, k)) for s in (a, b) if k*c <= s <= k*d}
    points |= {(k*h, h) for h in (c, d) if a <= k*h <= b}
    return points


def leaf_log(w, box, witness):
    q, e = CASES[w]
    a, b, c, d = box
    sparse = a < 32
    require(not sparse or a == b, "sparse source must be fixed")
    t, z = map(F, witness[:2])
    require(t >= 1 and z > 0, "invalid source markers")
    x1, y1, k1 = scan(w, q, t, witness[2], sparse)
    x2, y2, k2 = scan(w, q, t, witness[3], sparse)
    require(y2 <= 1, "last output marker")
    total = k1+k2+ln(1/t)+e*ln(1/y2)+ln((b-a+1)*(d-c+1))
    if sparse:
        total += ln(sum(v*t**j for j, v in source(a).items()))
        z = F(1)
    else:
        poly = 1 + sum(math.comb(16,j)*z**j*t**(j-8) for j in range(9,17))
        total += BLOCKS*ln(poly)
    charge_s, charge_h = ln(1/(x1*z)), ln(1/(y1*x2))
    # -log(binomial(N,j)) has increasing successive differences.
    # Its piecewise-linear extension is convex. Thus a maximum over
    # the rectangle clipped by s <= (w+1)h occurs at a vertex.
    values = []
    for s, h in vertices(w, box):
        values.append(s*charge_s + charge_h*h.numerator/h.denominator
                      + neg_binom(s) + interpolate(h))
    return total + max(values)


def split(box, axis, cut):
    a, b, c, d = box
    if axis == "s":
        require(a <= cut < b, "invalid source split")
        return (a, cut, c, d), (cut+1, b, c, d)
    require(axis == "h" and c <= cut < d, "invalid intermediate split")
    return (a, b, c, cut), (a, b, cut+1, d)


def bound2(value):
    top = value.ln().next_plus()
    bot = D(2).ln()
    return top/(bot.next_plus() if top < 0 else bot.next_minus())


def verify(w, data):
    require(data["width"] == w, "incorrect width")
    counts = [0, 0]

    def visit(box, tree):
        a, b, c, d = box
        if tree is None:
            require(a > (w+1)*d, "omitted feasible rectangle")
            return D(0)
        if tree[0] in ("s", "h"):
            axis, cut, lo, hi = tree
            require(type(cut) is int, "noninteger subdivision")
            left, right = split(box, axis, cut)
            return visit(left, lo) + visit(right, hi)
        counts[int(a >= 32)] += 1
        upper = leaf_log(w, box, tree)
        # The floor -140 avoids underflow for negligible contributions.
        # exp, like ln, rounds to nearest even regardless of rounding mode.
        return max(D(-140), upper).exp().next_plus()

    sparse = sum(visit((s, s, 1, N), data["sparse"][str(s)])
                 for s in range(1, 32) if source(s))
    dense = visit((32, N, 1, N), data["dense"])
    print(f"w={w}: {counts[0]} sparse leaves, {counts[1]} dense leaves")
    for label, val in (("sparse", sparse), ("dense", dense), ("total", sparse+dense)):
        print(f"  log2 {label} <= {bound2(val).quantize(D('0.000000000001'))}")
    return bound2(sparse+dense)


if __name__ == "__main__":
    for width in map(int, sys.argv[1:] or CASES):
        path = Path(__file__).with_name(f"w{width}.json")
        result = verify(width, json.loads(path.read_text()))
        require(result < TARGET[width], "insufficient margin")
