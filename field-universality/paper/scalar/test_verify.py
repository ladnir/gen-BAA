"""Cross-check the weighted run identity and test certificate rejection."""
import collections
import itertools
import json
from math import comb
from pathlib import Path
import unittest

from verify import CASES, N, SHORT_LIMIT, check_cover, check_leaf


class CheckCounts(unittest.TestCase):
    def test_weighted_hypergeometric(self):
        # Compare coefficients of g^c, without evaluating g. Enumerating
        # legal transitions avoids assuming that all supports are realizable.
        for n in range(1, 11):
            counts = collections.Counter()

            def walk(i, state, h, u, c):
                if i == n:
                    counts[h, u, c] += 1
                    return
                for active, nxt in itertools.product(range(2), repeat=2):
                    if state + active + nxt != 1:
                        walk(i+1, nxt, h+active, u+nxt, c+state*(1-nxt))
            walk(0, 0, 0, 0, 0)
            for h in range(1, n+1):
                for e in range(n+1):
                    for c in range(h//2+1):
                        expected = comb(h-c, c) * sum(
                            comb(e, j)*comb(n-e, h-j) for j in range(h-c, h+1))
                        self.assertEqual(expected, sum(counts[h, u, c] for u in range(e+1)))

    def test_missing_profiles(self):
        e = CASES[1][0]
        check_cover([(32, 4*e, 16, 2*e)], e)
        for bad in [[(32, 4*e, 17, 2*e)], [(33, 4*e, 16, 2*e)],
                    [(32, 99, 16, 2*e), (101, 4*e, 16, 2*e)]]:
            with self.assertRaises(ValueError):
                check_cover(bad, e)

    def test_invalid_witness(self):
        path = Path(__file__).with_name('q1.json')
        rect, w = json.loads(path.read_text(), parse_float=str)[0]
        for i, value in enumerate([2, 0, ['run', '0.6', 1], ['pair', -1, 1]]):
            bad = w[:]
            bad[i] = value
            with self.assertRaises(ValueError):
                check_leaf(1, CASES[1][0], rect, bad)

    def test_characteristic(self):
        for q in CASES:
            if q > 1:
                power = 1
                while power * q**3 <= SHORT_LIMIT:
                    power *= q**3
                self.assertLessEqual(power, 2**45)
        self.assertEqual(N, 2**21)


if __name__ == '__main__':
    unittest.main()
