import os
import unittest
import numpy
import moments
import time
import sys

sys.path[:0] = ["../moments/"]

import Jackknife as jk
import LinearSystem_1D
import LinearSystem_2D


class LinearSystemTestCase(unittest.TestCase):
    def setUp(self):
        self.startTime = time.time()

    def tearDown(self):
        t = time.time() - self.startTime
        print("%s: %.3f seconds" % (self.id(), t))

    def test_matrix_drift_1D(self):
        Dref = dlim = numpy.genfromtxt(
            os.path.join(os.path.dirname(__file__), "test_files/drift_matrix_1D.csv"),
            delimiter=",",
        )
        d = LinearSystem_1D.calcD(25).todense()
        self.assertTrue(numpy.allclose(d, Dref))

    def test_drift_matrix_large_diagonals(self):
        # Products of sample indices. Above d = 65537 the diagonal does not
        # fit in a 32-bit signed int, so compare the sparse diagonals with
        # the same products computed in Python integers.
        d = 70001
        D = LinearSystem_1D.calcD(d)
        lower = numpy.array(
            [(i - 1) * (d - i) if i > 1 else 0 for i in range(1, d)], dtype=float
        )
        diagonal = numpy.array(
            [-2 * i * (d - i - 1) if 0 < i < d - 1 else 0 for i in range(d)],
            dtype=float,
        )
        upper = numpy.array(
            [(i + 1) * (d - i - 2) if i < d - 2 else 0 for i in range(d - 1)],
            dtype=float,
        )
        self.assertTrue(numpy.allclose(D.diagonal(-1), lower))
        self.assertTrue(numpy.allclose(D.diagonal(0), diagonal))
        self.assertTrue(numpy.allclose(D.diagonal(1), upper))

    def test_matrix_selection_1_1D(self):
        S1ref = dlim = numpy.genfromtxt(
            os.path.join(
                os.path.dirname(__file__), "test_files/selection_matrix_1_1D.csv"
            ),
            delimiter=",",
        )
        dims = numpy.array([25])
        ljk = jk.calcJK13(int(dims[0] - 1))
        s = LinearSystem_1D.calcS(dims[0], ljk)
        S = -0.1 * s
        self.assertTrue(numpy.allclose(S.todense(), S1ref))

    def test_matrix_selection_2_1D(self):
        S2ref = dlim = numpy.genfromtxt(
            os.path.join(
                os.path.dirname(__file__), "test_files/selection_matrix_2_1D.csv"
            ),
            delimiter=",",
        )
        dims = numpy.array([25])
        ljk = jk.calcJK23(int(dims[0] - 1))
        s = LinearSystem_1D.calcS2(dims[0], ljk)
        S = -1.0 * (1 - 2 * 0.1) * s
        self.assertTrue(numpy.allclose(S.todense(), S2ref))

    def test_matrix_selection_large_sample_size(self):
        # The selection coefficients i * (d - i) / d do not fit in a 32-bit int once
        # d is above 92,681. Build the matrix at d = 100,001 and compare its middle
        # row with the same entries computed in Python, which has no overflow. The
        # two-population builders with one population of size 1 must match it.
        d = 100001
        ljk = jk.calcJK13(d - 1)
        S = LinearSystem_1D.calcS(d, ljk).tocsr()
        i = d // 2
        g1 = i * (d - i) / d
        g2 = -(i + 1) * (d - 1 - i) / d
        i_bis = jk.index_bis(i, d - 1)
        i_ter = jk.index_bis(i + 1, d - 1)
        # (column of S, coefficient, jackknife row, jackknife column), as in calcS
        entries = [
            (i_bis, g1, i - 1, i_bis - 1),
            (i_bis - 1, g1, i - 1, i_bis - 2),
            (i_bis + 1, g1, i - 1, i_bis),
            (i_ter, g2, i, i_ter - 1),
            (i_ter - 1, g2, i, i_ter - 2),
            (i_ter + 1, g2, i, i_ter),
        ]
        expected = numpy.zeros(d)
        for col, g, r, c in entries:
            expected[col] += g * ljk[r, c]
        row = S.getrow(i).toarray()[0]
        self.assertTrue(numpy.allclose(row, expected, rtol=1e-12, atol=0))
        S_1 = LinearSystem_2D.calcS_1(numpy.array([d, 1]), ljk)
        S_2 = LinearSystem_2D.calcS_2(numpy.array([1, d]), ljk)
        self.assertEqual((S_1 != S).nnz, 0)
        self.assertEqual((S_2 != S).nnz, 0)

    def test_matrix_underdominance_1D(self):
        # Compares the underdominance matrix with a reference saved from the dense
        # jackknife code before #311, so changes to the jackknife storage or the
        # builder that alter its values are caught.
        Uref = numpy.genfromtxt(
            os.path.join(
                os.path.dirname(__file__), "test_files/underdominance_matrix_1D.csv"
            ),
            delimiter=",",
        )
        dims = numpy.array([25])
        ljk = jk.calcJK23(int(dims[0] - 1))
        U = LinearSystem_1D.calcUnderdominance(dims[0], ljk)
        self.assertTrue(numpy.allclose(U.todense(), Uref, rtol=1e-12, atol=0))

    def test_matrix_drift_2D(self):
        Dref = dlim = numpy.genfromtxt(
            os.path.join(os.path.dirname(__file__), "test_files/drift_matrix.csv"),
            delimiter=",",
        )
        dims = numpy.array([25, 30])
        d1 = LinearSystem_2D.calcD1(dims)
        d2 = LinearSystem_2D.calcD2(dims)
        d = d1.todense() + d2.todense()
        self.assertTrue(numpy.allclose(d, Dref))

    def test_matrix_selection_1_2D(self):
        S1ref = dlim = numpy.genfromtxt(
            os.path.join(
                os.path.dirname(__file__), "test_files/selection_matrix_1.csv"
            ),
            delimiter=",",
        )
        dims = numpy.array([25, 30])
        ljk = [jk.calcJK13(int(dims[i] - 1)) for i in range(len(dims))]
        s1 = LinearSystem_2D.calcS_1(dims, ljk[0])
        s2 = LinearSystem_2D.calcS_2(dims, ljk[1])
        S1 = -0.1 * s1 + 0.4 * s2
        self.assertTrue(numpy.allclose(S1.todense(), S1ref))

    def test_matrix_selection_2_2D(self):
        S2ref = dlim = numpy.genfromtxt(
            os.path.join(
                os.path.dirname(__file__), "test_files/selection_matrix_2.csv"
            ),
            delimiter=",",
        )
        dims = numpy.array([25, 30])
        ljk = [jk.calcJK23(int(dims[i] - 1)) for i in range(len(dims))]
        s1 = LinearSystem_2D.calcS2_1(dims, ljk[0])
        s2 = LinearSystem_2D.calcS2_2(dims, ljk[1])
        S2 = -0.8 * s1 + 0.2 * s2
        self.assertTrue(numpy.allclose(S2.todense(), S2ref))

    def test_matrix_underdominance_2D(self):
        # Compares the two-population underdominance matrices with a reference saved
        # from the dense jackknife code before #311. The reference is stored as
        # (row, col, value) triplets of the nonzero entries to keep the file small.
        ref = numpy.genfromtxt(
            os.path.join(
                os.path.dirname(__file__), "test_files/underdominance_matrix.csv"
            ),
            delimiter=",",
            skip_header=1,
        )
        dims = numpy.array([25, 30])
        Uref = numpy.zeros((dims.prod(), dims.prod()))
        Uref[ref[:, 0].astype(int), ref[:, 1].astype(int)] = ref[:, 2]
        ljk = [jk.calcJK23(int(dims[i] - 1)) for i in range(len(dims))]
        u1 = LinearSystem_2D.calcUnderdominance_1(dims, ljk[0])
        u2 = LinearSystem_2D.calcUnderdominance_2(dims, ljk[1])
        U = -0.8 * u1 + 0.2 * u2
        self.assertTrue(numpy.allclose(U.todense(), Uref, rtol=1e-12, atol=0))

    def test_matrix_migration_2D(self):
        Mref = dlim = numpy.genfromtxt(
            os.path.join(os.path.dirname(__file__), "test_files/migration_matrix.csv"),
            delimiter=",",
        )
        dims = numpy.array([25, 30])
        m = numpy.array([[1, 5], [10, 1]])
        ljk = [jk.calcJK13(int(dims[i] - 1)) for i in range(len(dims))]
        m1 = LinearSystem_2D.calcM_1(dims, ljk[1])
        m2 = LinearSystem_2D.calcM_2(dims, ljk[0])
        M = m[0, 1] * m1 + m[1, 0] * m2

        self.assertTrue(numpy.allclose(M.todense(), Mref))

    def test_neutral_steady_state_small_sample_sizes(self):
        # Neutral steady states do not use the jackknife, which needs n >= 4, so
        # they work at any sample size and match the expected theta / i.
        for n in range(1, 8):
            fs = LinearSystem_1D.steady_state_1D(n)
            expected = [0] + [1.0 / i for i in range(1, n)] + [0]
            self.assertTrue(numpy.allclose(fs, expected))
        fs1 = moments.Demographics1D.snm([2])
        self.assertTrue(numpy.allclose(fs1.data, [0, 1, 0]))
        fs2 = moments.Demographics2D.snm([1, 1])
        self.assertTrue(numpy.allclose(fs2.data, [[0, 0.5], [0.5, 0]]))
        self.assertEqual(fs2.shape, (2, 2))

    def test_steady_state(self):
        # test that integrating from steady_state doesn't make us leave steady state
        for gamma in [-10, 1, 10]:
            for h in [-0.1, 0.2, 1]:
                n = 100
                steady = moments.LinearSystem_1D.steady_state_1D(n, gamma=gamma, h=h)
                after = moments.Integration_nomig.integrate_nomig(
                    steady, Npop=[1], tf=1, gamma=gamma, h=h
                )
        self.assertTrue(numpy.allclose(steady, after))


class MatrixCacheTestCase(unittest.TestCase):
    # Matrices built with the jackknife depend only on the sample sizes, so they are
    # kept in memory for the session: two-population matrices in
    # moments.Integration._matrix_cache, keyed by (builder, n_i, n_j), and
    # one-population selection matrices in LinearSystem_1D._selection_cache, keyed
    # by n. Reusing them must not change any results.

    def setUp(self):
        moments.Integration._matrix_cache.clear()
        LinearSystem_1D._selection_cache.clear()

    def test_two_population_cache_keys(self):
        # Selection only in the first population and migration in both directions
        # store those matrices for sample sizes (10, 14), and no selection
        # matrices for the second population.
        fs = moments.Demographics1D.snm([24]).split(0, 10, 14)
        fs.integrate([1, 2], 0.1, m=[[0, 1], [2, 0]], gamma=[-1, 0])
        expected = {
            (LinearSystem_2D.calcS_1, 10, 14),
            (LinearSystem_2D.calcS2_1, 10, 14),
            (LinearSystem_2D.calcUnderdominance_1, 10, 14),
            (LinearSystem_2D.calcM_1, 10, 14),
            (LinearSystem_2D.calcM_2, 10, 14),
        }
        self.assertEqual(set(moments.Integration._matrix_cache), expected)

    def test_one_population_cache_keys(self):
        # Steady states and integration with selection store the selection
        # matrices by sample size, also per population without migration, and
        # neutral calls store nothing.
        moments.Demographics1D.snm([12])
        self.assertEqual(set(LinearSystem_1D._selection_cache), set())
        LinearSystem_1D.steady_state_1D(20, gamma=-1.0)
        self.assertEqual(set(LinearSystem_1D._selection_cache), {20})
        moments.Demographics1D.snm([30]).integrate([2.0], 0.1, gamma=-1.0)
        self.assertEqual(set(LinearSystem_1D._selection_cache), {20, 30})
        fs = moments.Demographics1D.snm([24]).split(0, 10, 14)
        fs.integrate([1, 2], 0.1, gamma=[0, -1])
        self.assertEqual(set(LinearSystem_1D._selection_cache), {14, 20, 30})

    def test_cached_matrices_give_same_results(self):
        # A repeated call that reuses cached matrices gives bit-identical results
        # to the first call, even after a call with different rates in between,
        # so using the cached matrices never changes them.
        def two_pops(gamma, h, m):
            fs = moments.Demographics1D.snm([24]).split(0, 10, 14)
            fs.integrate([1, 2], 0.1, m=m, gamma=gamma, h=h)
            return fs.data

        def one_pop_steady(gamma, h):
            return LinearSystem_1D.steady_state_1D(20, gamma=gamma, h=h)

        def one_pop_integrate(gamma, h):
            fs = moments.Demographics1D.snm([30])
            fs.integrate([2.0], 0.1, gamma=gamma, h=h)
            return fs.data

        for f, args, other in [
            (
                two_pops,
                ([-1, 2], [0.3, 0.5], [[0, 1], [2, 0]]),
                ([4, -3], [0.9, 0.1], [[0, 5], [0.5, 0]]),
            ),
            (one_pop_steady, (-1.0, 0.3), (4.0, 0.9)),
            (one_pop_integrate, (-1.0, 0.3), (4.0, 0.9)),
        ]:
            first = f(*args)
            f(*other)
            again = f(*args)
            self.assertTrue(numpy.array_equal(first, again))


if __name__ == "__main__":
    unittest.main()
