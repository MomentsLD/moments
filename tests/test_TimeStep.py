import unittest

import numpy as np
import moments


def max_rel_error(fs, ref):
    # Largest relative difference over the entries that are not masked
    unmasked = ~ref.mask
    return np.max(np.abs(fs.data[unmasked] / ref.data[unmasked] - 1))


class AdaptiveTimeStep(unittest.TestCase):
    # With adapt_dt=True, each step is compared with two half steps, and steps are
    # shortened where they disagree. After a sudden reduction in population size,
    # the rare-variant entries of a large sample change much faster than one
    # default time step, and the default steps give large errors. The references
    # below use dt_fac=0.001, which agrees with much smaller steps to about 1e-6.

    def test_one_population_bottleneck(self):
        # A sudden tenfold reduction with n = 10,000 (integrate_neutral). The default
        # steps are off by about 10%; adaptive steps match the reference.
        fs0 = moments.Demographics1D.snm([10000])
        ref = fs0.copy()
        ref.integrate([0.1], 0.02, dt_fac=0.001)
        fs = fs0.copy()
        fs.integrate([0.1], 0.02)
        self.assertGreater(max_rel_error(fs, ref), 1e-2)
        fs = fs0.copy()
        fs.integrate([0.1], 0.02, adapt_dt=True)
        self.assertLess(max_rel_error(fs, ref), 1e-3)

    def test_one_population_bottleneck_with_selection(self):
        # The same reduction with selection (integrate_nomig).
        fs0 = moments.Demographics1D.snm([10000])
        ref = fs0.copy()
        ref.integrate([0.1], 0.02, gamma=-1.0, dt_fac=0.001)
        fs = fs0.copy()
        fs.integrate([0.1], 0.02, gamma=-1.0)
        self.assertGreater(max_rel_error(fs, ref), 1e-2)
        fs = fs0.copy()
        fs.integrate([0.1], 0.02, gamma=-1.0, adapt_dt=True)
        self.assertLess(max_rel_error(fs, ref), 1e-3)

    def test_two_populations_bottleneck_with_migration(self):
        # A sudden 200-fold reduction in the first of two populations with migration
        # (integrate_nD), with sample sizes 500 and 20. The tolerance applies to each
        # step, and entries for alleles fixed in one population and absent from the
        # other build up over many steps, so the result is accurate to about 1e-3.
        fs0 = moments.Demographics1D.snm([520]).split(0, 500, 20)
        m = [[0, 1], [1, 0]]
        ref = fs0.copy()
        ref.integrate([0.005, 1], 0.02, m=m, dt_fac=0.001)
        fs = fs0.copy()
        fs.integrate([0.005, 1], 0.02, m=m)
        self.assertGreater(max_rel_error(fs, ref), 1e-2)
        fs = fs0.copy()
        fs.integrate([0.005, 1], 0.02, m=m, adapt_dt=True)
        self.assertLess(max_rel_error(fs, ref), 2e-3)

    def test_unchanged_when_no_step_is_shortened(self):
        # At equilibrium and constant size, the full step and the two half steps
        # agree, so no step is shortened and adapt_dt=True gives exactly the same
        # result as the default, without and with selection.
        n = 100
        for gamma in (0, -1.0):
            fs0 = moments.Spectrum(
                moments.LinearSystem_1D.steady_state_1D(n, gamma=gamma)
            )
            fs = fs0.copy()
            fs.integrate([1], 0.1, gamma=gamma)
            fs_adapt = fs0.copy()
            fs_adapt.integrate([1], 0.1, gamma=gamma, adapt_dt=True)
            self.assertTrue(np.array_equal(fs.data, fs_adapt.data))

    def test_three_populations_with_migration(self):
        # With three or more populations, integrate_nD updates the spectrum in place,
        # so the full step and the two half steps must each start from their own copy
        # of the spectrum. A sudden reduction in one population with migration.
        fs0 = moments.Demographics1D.snm([30]).split(0, 10, 20).split(1, 10, 10)
        m = [[0, 1, 0.5], [1, 0, 2], [0.3, 1, 0]]
        ref = fs0.copy()
        ref.integrate([0.05, 2, 0.5], 0.02, m=m, dt_fac=0.001)
        fs = fs0.copy()
        fs.integrate([0.05, 2, 0.5], 0.02, m=m, adapt_dt=True)
        self.assertLess(max_rel_error(fs, ref), 1e-3)


if __name__ == "__main__":
    unittest.main()
