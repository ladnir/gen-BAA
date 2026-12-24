"""Verify a complete finite bound for each of the four-input cases.

Run python field-universality/paper/four/verify.py with Python 3.10+.
Only the standard library and the neighboring check_arithmetic.py are needed.
The search that generated the witnesses is never run during verification.
"""

from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import lru_cache
import json
from math import log2
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check_arithmetic import (FOUR_CASES as CASES, N, below, mds, require,
                              source_counts, sparse, sqrt_upper)


def check_table(cases):
    source = (HERE.parent / "small-scan-certificate.tex").read_text(encoding="utf-8")
    printed = re.findall(r"^(\d+)&(\d+)&(\d+)&(\d+)&-([.\d]+)", source, re.M)
    rows = [(str(q), str(e), str(1 if q == 32 else 4*q),
             str(len(cases[f"{q}-{e}"])), bits) for q, e, bits in CASES]
    require(printed == rows, "Manuscript table does not match the checked cases")


@lru_cache(maxsize=10000)
def log_bounds(n):
    # Decimal.ln is correctly rounded to nearest. The adjacent representable
    # values enclose the exact result. All subsequent operations are rational.
    require(n > 0, "Logarithm domain")
    if n == 1:
        return F(0), F(0)
    with localcontext() as ctx:
        ctx.prec = 40
        value = Decimal(n).ln()
        return F(value.next_minus()), F(value.next_plus())


def upper(x):
    if x == 1:
        return F(0)
    return log_bounds(x.numerator)[1] - log_bounds(x.denominator)[0]


def interval_passes(q, e, row):
    lo, hi, *values = row
    tau, z, x, y, v = map(F, values)
    require(tau >= 1 and min(z, x, y, v) > 0, "Nonpositive witness")
    g = F(1, q) + F(q - 1, q) / tau
    rho = F(e, N - e)
    t = rho + sqrt_upper(4 * g * rho)
    require(rho < t < 1 and (t - rho)**2 >= 4 * g * rho, "Tail parameters")
    y = min(y, t)
    Q = 1 + 56*z**5*tau + 28*z**6*tau**2 + 8*z**7*tau**3 + z**8*tau**4
    lam = max(1 + x*y*v, g*x/v + (1+x)*y)
    C = max(1, 1/v)
    # Natural log of 2^80 times the interval size and the terms independent
    # of s in eq:small-endpoint. Upper bounds use positive multipliers only.
    constant = (upper(2**80 * (hi-lo+1) * 2 * (N+1) * C / tau)
                + (N//8) * upper(Q) + N * upper(lam) + 2*e * upper(t/y))
    for s in (lo, hi):
        bound = constant + s * upper(F(s, N) / (x*z)) + (N-s) * upper(F(N-s, N))
        if bound >= 0:
            return False
    return True


def verify(cases):
    require(set(cases) == {f"{q}-{e}" for q, e, _ in CASES}, "Unexpected case list")
    for q, e, bits in CASES:
        cover = cases[f"{q}-{e}"]
        start = 129
        for row in cover:
            lo, hi = row[:2]
            require(type(lo) is int and type(hi) is int and
                    start == lo <= hi <= 4*e < N, f"Invalid cover for {q}, {e}")
            require(interval_passes(q, e, row), f"Failed interval {q}, {e}, {lo}, {hi}")
            start = hi + 1
        require(start == 4*e + 1, "Incomplete bulk coverage")
        tau = 1 if q == 32 else 4*q
        g = F(1, q) + F(q - 1, q*tau)
        counts = source_counts(mds(4), 8, tau, 128)
        total = sparse(counts, e, tau, g, False) + F(len(cover), 2**80)
        below(total, bits, f"Four inputs q={q}, e={e}")
        # Floating point is only for the diagnostic line below.
        print(f"q={q:4} e={e}  intervals={len(cover):2}  log2(bound) ~ {log2(total):.9f}"
              f"  verified < -{bits}")
    d = F(230897, N)
    require(d * upper(d) + (1-d) * upper(1-d) + upper(2)/2 < 0, "Binary GV comparison")
    print("All nine bounds and the binary GV comparison passed.")


if __name__ == "__main__":
    data = json.loads((HERE / "witnesses.json").read_text(encoding="utf-8"))
    verify(data)
    check_table(data)
