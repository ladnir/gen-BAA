"""Search for certificates. The separate verifier checks all inequalities."""
import ctypes as ct
import json
import math
import sys
import time
from pathlib import Path

from scipy.optimize import minimize
from verify import CASES, N, BLOCKS, source, vertices, split, leaf_log, verify

library = ct.CDLL(str(Path(__file__).with_name("search.so").resolve()))
run = library.scan
ptr = ct.POINTER(ct.c_double)
run.argtypes = [ct.c_int, ct.c_double, ct.c_double, ct.c_double, ct.c_int, ptr, ptr]
run.restype = ct.c_double


def scan(w, x, y, t, sparse, output=False):
    v = (ct.c_double * (1+w*2**(w-1)))() if output else None
    c = ct.c_double()
    rate = run(w, x, y, t, sparse, v, ct.byref(c))
    return rate*N + c.value, v


def log_choose(s):
    return math.lgamma(N+1) - math.lgamma(s+1) - math.lgamma(N-s+1)


def log_sum(terms):
    z = max(terms)
    return z + math.log(sum(math.exp(v-z) for v in terms))


def point(w, s, h, prior=None, mode=0):
    """Select logarithms of the markers for one representative profile."""
    q, e = CASES[w]
    sparse = s < 32
    if sparse:
        poly = [(d, math.log(c)) for d, c in source(int(s)).items()]
    else:
        poly = [(d, math.log(math.comb(16, d))) for d in range(9, 17)]
    entropy = log_choose(s) + log_choose(h)

    def objective(u):
        x1, y1, x2, y2, t = u[:5]
        if sparse:
            src = log_sum([a+d*t for d, a in poly])
        else:
            z = u[5]
            src = BLOCKS*log_sum([0.] + [a+d*z+(d-8)*t for d, a in poly])-s*z
        v1 = scan(w, x1, y1, t, sparse)[0]
        v2 = scan(w, x2, y2, t, sparse)[0]
        return (src-t + v1 + v2 - s*x1 - h*(y1+x2) - e*y2 - entropy)/max(10., s+h)

    bounds = [(-40, 28), (-30, 6), (-40, 28), (-30, 0), (0, 42)]
    if not sparse:
        bounds.append((-50, 30))
    t0 = math.log(q)
    guess = [math.log(s/N)/(w+1), -min(8, s/h), math.log(h/N)/(w+1), -min(8, h/e), t0]
    if not sparse:
        guess.append(-.5*t0 + math.log(s/N)/9)
    if prior is not None:
        guess = prior
    if mode == 0:
        out = minimize(objective, guess, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 90, "ftol": 1.e-11, "eps": 1.e-6})
    else:
        out = minimize(objective, guess, method="Nelder-Mead", bounds=bounds,
                       options={"maxiter": 650, "fatol": 1.e-10, "xatol": 1.e-6})
    return out.x


def witness(w, u):
    sparse = len(u) == 5
    x1, y1, x2, y2, t = u[:5]
    z = 0. if sparse else u[5]

    def make(x, y):
        v = scan(w, x, y, t, sparse, True)[1]
        return [repr(math.exp(x)), repr(math.exp(y)), "1"] + [repr(a) for a in v[1:]]

    return [repr(math.exp(t)), repr(math.exp(z)), make(x1, y1), make(x2, y2)]


def approx(w, box, u):
    """Quick rejection test. Acceptance always requires the exact verifier."""
    _, e = CASES[w]
    a, b, c, d = box
    sparse = a < 32
    x1, y1, x2, y2, t = u[:5]
    z = 0 if sparse else u[5]
    if sparse:
        src = log_sum([math.log(v)+j*t for j, v in source(a).items()])
    else:
        src = BLOCKS*log_sum([0.]+[math.log(math.comb(16, j))+j*z+(j-8)*t for j in range(9, 17)])
    fixed = (src-t-e*y2 + scan(w, x1, y1, t, sparse)[0] + scan(w, x2, y2, t, sparse)[0]
             + math.log((b-a+1)*(d-c+1)))
    return max(fixed-s*(x1+z)-float(h)*(y1+x2)-log_choose(s)-log_choose(float(h))
               for s, h in vertices(w, box))/math.log(2)


def initial(w, s, h):
    q, e = CASES[w]
    t = max(11., 13.-(s-9)*.25) if s < 32 else min(math.log(q)+1, math.log(N/s)+1.)
    x = s/h
    u = [math.log(x), -math.log1p(x)-0.03, math.log(h/e), -h/e, t]
    if s >= 32:
        u.append(-.5*t+math.log(s/N)/9)
    return u


def gap(a, b):
    """Estimate the error from replacing a concave log binomial by a chord."""
    return log_choose((a+b)/2) - (log_choose(a)+log_choose(b))/2


def cover(w, root):
    """Try inherited and local parameters, then split the more curved axis."""
    count = 0
    start = time.monotonic()

    def rec(box, prev=None):
        nonlocal count
        a, b, c, d = box
        if a > (w+1)*d:
            return None
        bb, cc = min(b, (w+1)*d), max(c, (a+w)//(w+1))
        s, h = (a+bb)/2, (cc+d)/2
        if s < 32:
            s = int(s)
        target = -86
        best = 1.e100
        winner = None

        def attempt(u):
            nonlocal best, winner
            val = approx(w, box, u)
            if val < best:
                best, winner = val, u
            if val > target:
                return None
            wit = witness(w, u)
            real = float(leaf_log(w, box, wit))/math.log(2)
            if real > target+5:
                return None
            return wit

        if prev is not None and (res := attempt(prev)):
            return res
        if res := attempt(initial(w, s, h)):
            return res
        if s >= 32 and (res := attempt(point(w, s, h))):
            return res
        gs, gh = gap(a, bb), gap(cc, d)
        if ((s < 32 and (d < 500 or cc > 100000))
                or (s >= 32 and (best < max(gs, gh) or s < 5000 or max(gs, gh) < 2000))):
            if res := attempt(point(w, s, h, winner, 1)):
                return res
        if a == bb and cc == d:
            raise ValueError((w, box, best, winner))
        count += 1
        axis, cut = ("s", int(s)) if gs > gh else ("h", int(h))
        lo, hi = split(box, axis, cut)
        return [axis, cut, rec(lo, winner), rec(hi, winner)]

    data = rec(root)
    print(f"w={w}: {root}, {count} splits in {time.monotonic()-start:.1f}s", flush=True)
    return data


if __name__ == "__main__":
    w = int(sys.argv[1])
    name = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f"candidate-w{w}.json")
    data = {"width": w, "sparse": {}, "dense": cover(w, (32, N, 1, N))}
    for s in range(1, 32):
        if source(s):
            data["sparse"][str(s)] = cover(w, (s, s, 1, N))
    verify(w, data)
    with name.open("x") as output:
        json.dump(data, output, separators=(',', ':'))
