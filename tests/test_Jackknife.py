import tracemalloc
import unittest
import numpy
import moments


def _index_bis_py(i, n):
    """Column index with the product i*n evaluated in floating point."""
    return int(
        min(
            max(moments.Jackknife.python2round(float(i) * n / (n + 1.0)), 2),
            n - 2,
        )
    )


def _index_bis_int32(i, n):
    """Same formula with the product wrapped as a 32-bit signed int."""
    wrapped = (i * n + 2**31) % 2**32 - 2**31
    return int(
        min(
            max(moments.Jackknife.python2round(float(wrapped) / float(n + 1)), 2),
            n - 2,
        )
    )


def _dense_jk13(n):
    """Previous dense one-step jackknife: three nonzero entries per row."""
    J = numpy.zeros((n, n - 1))
    for i in range(n):
        ibis = _index_bis_py(i + 1, n) - 1
        J[i, ibis - 1] = (
            (1.0 + n)
            * (
                4.0
                + (1.0 + i) ** 2 * (6.0 + 5.0 * n + n**2)
                - (i + 1.0) * (14.0 + 9.0 * n + n**2)
                - (4.0 + n) * (-5.0 - n + 2.0 * (i + 1.0) * (2.0 + n)) * (ibis + 1.0)
                + (12.0 + 7.0 * n + n**2) * (ibis + 1.0) ** 2
            )
            / (2.0 + n)
            / (3.0 + n)
            / (4.0 + n)
            / 2.0
        )
        J[i, ibis] = (
            -(1.0 + n)
            * (
                (2.0 + i) * (2.0 + n) * (-6.0 - n + (i + 1.0) * (3.0 + n))
                - 2.0 * (4.0 + n) * (-1.0 + (i + 1.0) * (2.0 + n)) * (ibis + 1.0)
                + (12.0 + 7.0 * n + n**2) * (ibis + 1.0) ** 2
            )
            / (2.0 + n)
            / (3.0 + n)
            / (4.0 + n)
        )
        J[i, ibis + 1] = (
            (1.0 + n)
            * (
                (2.0 + i) * (2.0 + n) * (-2.0 + (i + 1.0) * (3.0 + n))
                - (4.0 + n) * (1.0 + n + 2.0 * (i + 1.0) * (2.0 + n)) * (ibis + 1.0)
                + (12.0 + 7.0 * n + n**2) * (ibis + 1.0) ** 2
            )
            / (2.0 + n)
            / (3.0 + n)
            / (4.0 + n)
            / 2.0
        )
    return J


def _dense_jk23(n):
    """Previous dense two-step jackknife: three nonzero entries per row."""
    J = numpy.zeros((n + 1, n - 1))
    for i in range(n + 1):
        ibis = _index_bis_py(i + 1, n) - 1
        if i == n - 1 or i == n:
            ibis = n - 3
        J[i, ibis - 1] = (
            (1.0 + n)
            * (
                12.0
                + (1.0 + i) ** 2 * (6.0 + 5.0 * n + n**2)
                - (i + 1.0) * (22.0 + 13.0 * n + n**2)
                - (5.0 + n) * (-8.0 - n + 2.0 * (i + 1.0) * (2.0 + n)) * (ibis + 1.0)
                + (20.0 + 9.0 * n + n**2) * (ibis + 1.0) ** 2
            )
            / (3.0 + n)
            / (4.0 + n)
            / (5.0 + n)
            / 2.0
        )
        J[i, ibis] = (
            -(1.0 + n)
            * (
                (2.0 + i) * (2.0 + n) * (-9.0 - n + (i + 1.0) * (3.0 + n))
                - 2.0 * (5.0 + n) * (-2.0 + (i + 1.0) * (2.0 + n)) * (ibis + 1.0)
                + (20.0 + 9.0 * n + n**2) * (ibis + 1.0) ** 2
            )
            / (3.0 + n)
            / (4.0 + n)
            / (5.0 + n)
        )
        J[i, ibis + 1] = (
            (1.0 + n)
            * (
                (2.0 + i) * (2.0 + n) * (-4.0 + (i + 1.0) * (3.0 + n))
                - (5.0 + n) * (n + 2.0 * (i + 1.0) * (2.0 + n)) * (ibis + 1.0)
                + (20.0 + 9.0 * n + n**2) * (ibis + 1.0) ** 2
            )
            / (3.0 + n)
            / (4.0 + n)
            / (5.0 + n)
            / 2.0
        )
    return J


def _scatter(J, shape):
    dense = numpy.zeros(shape)
    for i in range(shape[0]):
        for j in range(shape[1]):
            dense[i, j] = J[i, j]
    return dense


class JackknifeTestCase(unittest.TestCase):
    def test_jk_one_jump(self):
        n = 100
        xx = numpy.array([1.0 / i for i in range(1, n)])
        yy = [1.0 / i for i in range(1, n + 1)]
        J = moments.Jackknife.calcJK13(n)
        # weights sit at columns ibis-1, ibis, ibis+1
        c = J.ibis
        w = J.weights
        zz = w[:, 0] * xx[c - 1] + w[:, 1] * xx[c] + w[:, 2] * xx[c + 1]
        self.assertTrue(numpy.allclose(zz, yy, atol=3e-04))

    def test_jk_two_jumps(self):
        n = 100
        xx = numpy.array([1.0 / i for i in range(1, n)])
        yy = [1.0 / i for i in range(1, n + 2)]
        J = moments.Jackknife.calcJK23(n)
        c = J.ibis
        w = J.weights
        zz = w[:, 0] * xx[c - 1] + w[:, 1] * xx[c] + w[:, 2] * xx[c + 1]
        self.assertTrue(numpy.allclose(zz, yy, atol=8e-04))

    def test_stored_rows_match_dense_reconstruction(self):
        # Each stored row is the three nonzero entries of the old dense matrix.
        for n in (12, 25, 40, 75):
            stored13 = _scatter(moments.Jackknife.calcJK13(n), (n, n - 1))
            stored23 = _scatter(moments.Jackknife.calcJK23(n), (n + 1, n - 1))
            dense13 = _dense_jk13(n)
            dense23 = _dense_jk23(n)
            self.assertTrue(numpy.array_equal(stored13, dense13))
            self.assertTrue(numpy.array_equal(stored23, dense23))

    def test_selection_steady_state_three_column_memory(self):
        # The steady state with selection builds both jackknives. The old dense
        # arrays are n x (n - 1) and (n + 1) x (n - 1) float64.
        n = 18000
        one_dense = n * (n - 1) * 8
        tracemalloc.start()
        try:
            fs = moments.LinearSystem_1D.steady_state_1D(n, gamma=-1.0)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(len(fs), n + 1)
        self.assertGreater(float(fs[n // 2]), 0.0)
        self.assertLess(peak, one_dense)

    def test_index_bis_large_n(self):
        # i*n does not fit in a signed 32-bit int once n is past 46340.
        n = 100000
        mismatches = 0
        int32_disagreements = 0
        for i in range(1, n + 2):
            got = moments.Jackknife.index_bis(i, n)
            ref = _index_bis_py(i, n)
            wrapped = _index_bis_int32(i, n)
            if got != ref:
                mismatches += 1
            if got != wrapped:
                int32_disagreements += 1
        self.assertEqual(mismatches, 0)
        self.assertGreater(int32_disagreements, 0)


if __name__ == "__main__":
    unittest.main()
