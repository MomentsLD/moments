import tracemalloc
import unittest
import numpy
import moments
import time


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
    rows = numpy.arange(len(J.ibis))
    centers = numpy.asarray(J.ibis)
    dense[rows, centers - 1] = J.weights[:, 0]
    dense[rows, centers] = J.weights[:, 1]
    dense[rows, centers + 1] = J.weights[:, 2]
    return dense


class _UseDenseJackknife(object):
    """Build steady states and integrations from the dense three-nonzero rows."""

    def __enter__(self):
        self._jk = moments.Jackknife
        self._saved = (self._jk.calcJK13, self._jk.calcJK23)
        self._jk.calcJK13 = _dense_jk13
        self._jk.calcJK23 = _dense_jk23
        return self

    def __exit__(self, exc_type, exc, tb):
        self._jk.calcJK13, self._jk.calcJK23 = self._saved
        return False


def _max_abs(a, b):
    return float(numpy.max(numpy.abs(numpy.asarray(a) - numpy.asarray(b))))


class JackknifeTestCase(unittest.TestCase):
    def setUp(self):
        self.startTime = time.time()

    def tearDown(self):
        t = time.time() - self.startTime
        print("%s: %.3f seconds" % (self.id(), t))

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
            diff13 = _max_abs(stored13, dense13)
            diff23 = _max_abs(stored23, dense23)
            nnz13 = int(numpy.count_nonzero(dense13))
            nnz23 = int(numpy.count_nonzero(dense23))
            print(
                "weights n=%d jk13 max abs %.3e nnz %d; jk23 max abs %.3e nnz %d"
                % (n, diff13, nnz13, diff23, nnz23)
            )
            self.assertTrue(numpy.array_equal(stored13, dense13))
            self.assertTrue(numpy.array_equal(stored23, dense23))

    def test_steady_state_matches_dense_reconstruction(self):
        # gamma = 0 and gamma != 0 both read the same three columns.
        sample_sizes = (12, 25, 40, 75)
        cases = (
            (0.0, 0.5),
            (0.0, 0.2),
            (-1.5, 0.3),
            (2.0, 0.8),
            (-4.0, 0.0),
            (1.0, 1.0),
        )
        with _UseDenseJackknife():
            dense = {
                (n, gamma, h): moments.LinearSystem_1D.steady_state_1D(
                    n, gamma=gamma, h=h
                )
                for n in sample_sizes
                for gamma, h in cases
            }
        for n in sample_sizes:
            for gamma, h in cases:
                got = moments.LinearSystem_1D.steady_state_1D(n, gamma=gamma, h=h)
                diff = _max_abs(got, dense[(n, gamma, h)])
                print("steady n=%d gamma=%s h=%s max abs %.3e" % (n, gamma, h, diff))
                self.assertTrue(numpy.array_equal(got, dense[(n, gamma, h)]))

    def test_snm_matches_dense_reconstruction(self):
        for n in (20, 40, 100):
            with _UseDenseJackknife():
                dense = moments.Demographics1D.snm([n])
            got = moments.Demographics1D.snm([n])
            diff = _max_abs(got, dense)
            print("snm n=%d max abs %.3e" % (n, diff))
            self.assertTrue(numpy.array_equal(numpy.asarray(got), numpy.asarray(dense)))

    def test_integrate_matches_dense_reconstruction(self):
        # A short epoch. Without selection the one-population update does not
        # read the jackknife; with selection it does. Both must match the
        # dense rows.
        n = 40
        nu = 2.0
        t = 0.05
        runs = (
            {"gamma": 0.0},
            {"gamma": -1.5, "h": 0.3},
            {"gamma": 2.0, "h": 0.8},
        )
        start = moments.Demographics1D.snm([n])
        for kwargs in runs:
            with _UseDenseJackknife():
                dense = start.copy()
                dense.integrate([nu], t, **kwargs)
            got = start.copy()
            got.integrate([nu], t, **kwargs)
            diff = _max_abs(got, dense)
            h = kwargs.get("h", 0.5)
            print(
                "integrate n=%d nu=%s T=%s gamma=%s h=%s max abs %.3e"
                % (n, nu, t, kwargs["gamma"], h, diff)
            )
            self.assertTrue(numpy.array_equal(numpy.asarray(got), numpy.asarray(dense)))

    def test_snm_three_column_memory(self):
        # snm builds both jackknives. The old dense arrays are
        # n x (n - 1) and (n + 1) x (n - 1) float64.
        n = 18000
        one_dense = n * (n - 1) * 8
        both_dense = one_dense + (n + 1) * (n - 1) * 8
        tracemalloc.start()
        try:
            fs = moments.Demographics1D.snm([n])
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        print(
            "snm(%d) peak %d bytes (%.2f MiB); one dense jackknife %d bytes (%.2f MiB); both %d bytes (%.2f MiB)"
            % (
                n,
                peak,
                peak / 1024**2,
                one_dense,
                one_dense / 1024**2,
                both_dense,
                both_dense / 1024**2,
            )
        )
        self.assertEqual(len(fs), n + 1)
        self.assertGreater(float(fs[n // 2]), 0.0)
        self.assertLess(peak, one_dense)

    def test_index_bis_large_n(self):
        # i*n does not fit in a signed 32-bit int once n is past 46340.
        n = 100000
        mismatches = 0
        int32_disagreements = 0
        example = None
        for i in range(1, n + 2):
            got = moments.Jackknife.index_bis(i, n)
            ref = _index_bis_py(i, n)
            wrapped = _index_bis_int32(i, n)
            if got != ref:
                mismatches += 1
            if got != wrapped:
                int32_disagreements += 1
                if example is None:
                    example = (i, got, ref, wrapped)
        print(
            "index_bis n=%d i=1..%d mismatches vs double %d; int32 disagreements %d; first i=%d library=%d double=%d int32=%d"
            % (
                n,
                n + 1,
                mismatches,
                int32_disagreements,
                example[0],
                example[1],
                example[2],
                example[3],
            )
        )
        self.assertEqual(mismatches, 0)
        self.assertGreater(int32_disagreements, 0)


if __name__ == "__main__":
    unittest.main()
