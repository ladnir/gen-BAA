"""Independent small checks on the wide-scan verifier."""
from fractions import Fraction as F
from itertools import product
from math import comb
from random import Random
import unittest

from verify import BLOCKS, N, ln, masks, neg_binom, scan, source, split, step, verify


def rank(forms):
    """Row elimination of linear forms on a toy message space over F_5."""
    basis = {}
    for row in forms:
        for j in range(len(row)):
            a = row[j]
            if a and j in basis:
                row = tuple((x - a*y) % 5 for x, y in zip(row, basis[j]))
            elif a:
                basis[j] = tuple((x*pow(a, -1, 5)) % 5 for x in row)
                break
    return len(basis)


def state(forms):
    return sum(1 << i for i, f in enumerate(forms) if any(f)), rank(forms)


def concrete(old, incoming, v, y, tau):
    """Enumerate the two-point coefficient alphabet on actual linear forms."""
    total = F(0)
    for taps in product((1, 2), repeat=len(old)):
        out = tuple((x+sum(a*z for a, z in zip(taps, col))) % 5
                    for x, col in zip(incoming, zip(*old)))
        if any(out):
            total += y*v[state([out] + old[:-1])]
            # Impose one extra equation if no required form would vanish.
            if all(rank([out, f]) == 2 for f in old + [incoming] if any(f)):
                mask, _ = state([(0,)*len(out)] + old[:-1])
                total += v[mask, rank([out]+old[:-1])-1]/tau
        else:
            total += v[state([out] + old[:-1])]
    return total/(2**len(old))


class Checks(unittest.TestCase):
    def test_operator(self):
        rng = Random(1216)
        x, y, tau = F(2, 3), F(4, 7), F(15, 4)
        zero = (0, 0, 0, 0, 0)
        basis = [tuple(int(i == j) for i in range(5)) for j in range(5)]
        for w in (2, 4):
            v = {(m, r): F(1 + 3*m + 2*r) for m, r in masks(w)}
            bound = step(w, 2, tau, x, y, v)
            for m, r in masks(w):
                old = [zero] * w
                active = [i for i in range(w) if m & (1 << i)]
                rng.shuffle(active)
                for j, i in enumerate(active):
                    old[i] = basis[j] if j < r else basis[rng.randrange(r)]
                self.assertEqual(state(old), (m, r))
                inactive = concrete(old, zero, v, y, tau)
                for incoming in [basis[0], basis[-1], tuple(4*a for a in basis[0])]:
                    active = concrete(old, incoming, v, y, tau)
                    self.assertLessEqual(inactive + x*active, bound[m, r])

    def test_source(self):
        # At s<32 there can be at most three nonempty blocks.
        counts = [{} for _ in range(32)]
        for b in range(4):
            for sizes in product(range(9,17), repeat=b):
                s = sum(sizes)
                if s < 32:
                    count = comb(BLOCKS, b)
                    for j in sizes:
                        count *= comb(16, j)
                    deg = s-8*b
                    counts[s][deg] = counts[s].get(deg, 0) + count
        self.assertEqual([source(s) for s in range(32)], counts)

    def test_binomial(self):
        for j in (0, 1, 511, 512, 2048, 5000, N-1, N):
            self.assertGreaterEqual(neg_binom(j), ln(F(1, comb(N, j))))

    def test_rejections(self):
        with self.assertRaises(ValueError):
            split((1, 9, 2, 4), "h", 4)
        with self.assertRaisesRegex(ValueError, "omitted feasible rectangle"):
            verify(2, {"width": 2, "sparse": {"9": None}})
        with self.assertRaisesRegex(ValueError, "unordered ranks"):
            scan(2, 2048, F(1), [1, 1, 1, 1, 1, 4, 2], True)


if __name__ == "__main__":
    unittest.main()
