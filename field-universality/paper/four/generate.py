"""Find fresh four-input witnesses and check them before writing witnesses.json.

The search uses floating point. None of its optimization choices need to
be trusted. The separate verifier reads only the proposed rational values.
"""

from math import exp, log, sqrt
import json

from verify import CASES, HERE, N, interval_passes, verify


def minimize(f, lo, hi, steps=26):
    """Golden-section search on the first entry returned by f."""
    ratio = (sqrt(5) - 1) / 2
    x, y = hi - (hi-lo)*ratio, lo + (hi-lo)*ratio
    a, b = f(x), f(y)
    for _ in range(steps):
        if a[0] < b[0]:
            hi, y, b = y, x, a
            x = hi - (hi-lo)*ratio
            a = f(x)
        else:
            lo, x, a = x, y, b
            y = lo + (hi-lo)*ratio
            b = f(y)
    return min(a, b)


def candidate(q, e, s):
    alpha, beta = s/N, 2*e/N
    rho = e/(N-e)

    def fixed_tau(log_tau):
        tau = exp(log_tau)
        g = (1 + (q-1)/tau)/q
        t = rho + 2*sqrt(g*rho)
        if t >= 1:
            return (1e10/tau,)

        # Solve z Q'(z)/Q(z) = 8 alpha by bisection in w = tau z.
        a = 8*alpha
        lo, hi = 0., 100*tau
        target = a*tau**4
        for _ in range(46):
            w = (lo+hi)/2
            value = w**5*(56*(5-a) + w*(28*(6-a) + w*(8*(7-a) + w*(8-a))))
            if value > target:
                hi = w
            else:
                lo = w
        z = w/tau
        Q = 1 + w**5*(56 + w*(28 + w*(8+w)))/tau**4

        def scan(log_u):
            # At lambda=1+u, equalizing the transfer bounds yields
            # y = (1+u)/(1+x+g*x^2/u). Choose x at the stationary point
            # or the boundary y=t, whichever enforces y <= t.
            u = exp(log_u)
            k = g/u
            t0 = (1+u)/t - 1
            boundary = 2*t0/(1+sqrt(1+4*k*t0))
            a, b = k*(2*beta-alpha), beta-alpha
            stationary = (-b+sqrt(b*b+4*alpha*a))/(2*a)
            x = max(boundary, stationary)
            y = min(t, (1+u)/(1+x+k*x*x))
            cost = log(1+u) - alpha*log(x) + beta*log(t/y)
            return cost, x, y, u/(x*y)

        best, x, y, v = minimize(scan, -24, 24)
        return best + log(Q)/8 - alpha*log(z), tau, z, x, y, v

    return minimize(fixed_tau, 0, 20)[1:]


def intervals(q, e, lo, hi):
    values = candidate(q, e, (lo+hi)/2)
    row = [lo, hi, *(format(x, ".13g") for x in values)]
    if interval_passes(q, e, row):
        return [row]
    if lo == hi:
        raise ValueError(f"No admissible witness for {q}, {e}, {lo}")
    mid = (lo+hi)//2
    return intervals(q, e, lo, mid) + intervals(q, e, mid+1, hi)


if __name__ == "__main__":
    cases = {f"{q}-{e}": intervals(q, e, 129, 4*e) for q, e, _ in CASES}
    verify(cases)
    sections = [f'  "{key}": [\n    ' + ",\n    ".join(map(json.dumps, rows)) + "\n  ]"
                for key, rows in cases.items()]
    (HERE / "witnesses.json").write_text("{\n" + ",\n".join(sections) + "\n}\n",
                                          encoding="utf-8")
