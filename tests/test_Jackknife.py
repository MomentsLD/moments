import tracemalloc
import unittest
import numpy
import moments
import time


def _dense_jk13(n):
    """Previous dense one-step jackknife: three nonzero entries per row."""
    J = numpy.zeros((n, n - 1))
    for i in range(n):
        ibis = moments.Jackknife.index_bis(i + 1, n) - 1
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
        ibis = moments.Jackknife.index_bis(i + 1, n) - 1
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

    def test_three_column_matches_dense_spectrum(self):
        # Sample size 30. steady_state_1D builds the jackknife at this n.
        # gamma = 0 and gamma != 0 both go through the same three reads.
        n = 30
        gamma = -1.5
        h = 0.3
        stored13 = _scatter(moments.Jackknife.calcJK13(n), (n, n - 1))
        stored23 = _scatter(moments.Jackknife.calcJK23(n), (n + 1, n - 1))
        dense13 = _dense_jk13(n)
        dense23 = _dense_jk23(n)
        self.assertTrue(numpy.array_equal(stored13, dense13))
        self.assertTrue(numpy.array_equal(stored23, dense23))
        self.assertEqual(int(numpy.count_nonzero(dense13)), 3 * n)
        self.assertEqual(int(numpy.count_nonzero(dense23)), 3 * (n + 1))

        jk = moments.Jackknife
        saved = (jk.calcJK13, jk.calcJK23)
        jk.calcJK13 = _dense_jk13
        jk.calcJK23 = _dense_jk23
        try:
            neutral_dense = moments.LinearSystem_1D.steady_state_1D(n, gamma=0.0)
            selected_dense = moments.LinearSystem_1D.steady_state_1D(
                n, gamma=gamma, h=h
            )
        finally:
            jk.calcJK13, jk.calcJK23 = saved
        neutral = moments.LinearSystem_1D.steady_state_1D(n, gamma=0.0)
        selected = moments.LinearSystem_1D.steady_state_1D(n, gamma=gamma, h=h)
        neutral_diff = float(numpy.max(numpy.abs(neutral - neutral_dense)))
        selected_diff = float(numpy.max(numpy.abs(selected - selected_dense)))
        print(
            "n=%d gamma=0 max abs diff %.3e; gamma=%s h=%s max abs diff %.3e"
            % (n, neutral_diff, gamma, h, selected_diff)
        )
        self.assertTrue(numpy.array_equal(neutral, neutral_dense))
        self.assertTrue(numpy.array_equal(selected, selected_dense))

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
            "snm(%d) peak %.2f MiB; one dense jackknife %.2f MiB; both %.2f MiB"
            % (n, peak / 1024**2, one_dense / 1024**2, both_dense / 1024**2)
        )
        self.assertEqual(len(fs), n + 1)
        self.assertGreater(float(fs[n // 2]), 0.0)
        self.assertLess(peak, one_dense)


if __name__ == "__main__":
    unittest.main()
