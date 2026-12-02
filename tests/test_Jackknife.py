import unittest
import numpy
import moments
import time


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


if __name__ == "__main__":
    unittest.main()
