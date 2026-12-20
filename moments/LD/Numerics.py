import numpy as np

import copy
import itertools
import warnings
from scipy.sparse import block_diag, identity
from scipy.sparse.linalg import factorized
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import inv as spinv
import pickle

from . import Matrices
from . import Util

##
## Population split and admixture fucntions, used in moments.LD.LDstats class methods.
##


def split_h(h, pop_to_split, num_pops):
    """
    Split the single-locus (heterozygosity) statistics. `pop_to_split`
    specifies the population index, while `num_pops` specifies the current
    number of populations represented by `h`. Note that `h` must be "full",
    meaning that it contains all statistics given in
    `moments.LD.Util.het_names(num_pops)`.
    """
    h_from = h
    if len(h_from) != len(Util.het_names(num_pops)):
        raise ValueError("length of het statistics does not match specified num_pops")
    h_new = np.empty(int((num_pops + 1) * (num_pops + 2) / 2))
    c = 0
    hn = Util.het_names(num_pops)
    for ii in range(num_pops + 1):
        for jj in range(ii, num_pops + 1):
            if jj == num_pops:
                if ii == jj:
                    h_new[c] = h_from[hn.index("H_{0}_{0}".format(pop_to_split))]
                else:
                    if ii <= pop_to_split:
                        h_new[c] = h_from[
                            hn.index("H_{0}_{1}".format(ii, pop_to_split))
                        ]
                    else:
                        h_new[c] = h_from[
                            hn.index("H_{0}_{1}".format(pop_to_split, ii))
                        ]
            else:
                h_new[c] = h_from[hn.index("H_{0}_{1}".format(ii, jj))]

            c += 1

    return h_new


def split_ld(y, pop_to_split, num_pops):
    """
    Split the two-locus (LD) statistics. `pop_to_split` specifies the
    population index, while `num_pops` specifies the current number of
    populations represented by `y`. Note that `y` must be "full", meaning that
    it contains all statistics given in `moments.LD.Util.ld_names(num_pops)`.
    """
    mom_list_from = Util.ld_names(num_pops)
    mom_list_to = Util.ld_names(num_pops + 1)
    if len(y) != len(mom_list_from):
        raise ValueError("length of input data and number of populations do not match")
    lookup = {mom: ii for ii, mom in enumerate(mom_list_from)}
    idx = []
    for mom_to in mom_list_to:
        if mom_to in lookup:
            idx.append(lookup[mom_to])
        else:
            mom_to_split = mom_to.split("_")
            for jj in range(1, len(mom_to_split)):
                if int(mom_to_split[jj]) == num_pops:
                    mom_to_split[jj] = str(pop_to_split)
            mom_from = "_".join(mom_to_split)
            idx.append(lookup[Util.map_moment(mom_from)])
    return np.asarray(y, dtype=float)[idx]


def admix_h(h, num_pops, pop1, pop2, f):
    """
    Given heterozygosity statistics `h`, return a new array of single-locus
    statistics after admixture between `pop1` and `pop2`, with proportions `f`
    and `1-f`, respectively. `num_pops` is given as the number of populations
    represented by `h`.
    """
    Ah = Matrices.admix_h(num_pops, pop1, pop2, f)
    h_new = Ah.dot(h)
    return h_new


def admix_ld(ys, num_pops, pop1, pop2, f):
    """
    Given linkage disequilibrium statistics `y`, return a new array of
    two-locus statistics after admixture between `pop1` and `pop2`, with
    proportions `f` and `1-f`, respectively. `num_pops` is given as the number
    of populations represented by `y`.
    """
    y_new = []
    Ald = Matrices.admix_ld(num_pops, pop1, pop2, f)
    for y in ys:
        y_new.append(Ald.dot(y))
    return y_new


def admix(Y, num_pops, pop1, pop2, f):
    """
    Given a list of LD and heterozygosity statistics, return a new list of
    statistics after admixture between population indexes `pop1` and `pop2`
    with proportions `f` and `1-f`. `num_pops` is given as the number of
    populations represented by statistics in `Y`. The last element in `Y`
    should be the array of single-locus statistics, while the rest are LD
    statistics for different recombination values.
    """
    h = Y[-1]
    h_new = admix_h(h, num_pops, pop1, pop2, f)
    if len(Y) > 1:
        ys = Y[:-1]
        ys_new = admix_ld(ys, num_pops, pop1, pop2, f)
        return ys_new + [h_new]
    else:
        return [h_new]


##
## Transition matrices
##

# The LD drift, migration and mutation matrices are linear in 1/nu, the migration
# rates and theta. We build the matrix of each population for size 1, of each
# pair of populations for migration rate 1, and of each population for theta = 1,
# the first time each is needed, and keep them for the rest of the session. The
# matrices for given parameters are then sums of these, weighted by the
# parameter values.
_matrix_cache = {}


def drift(num_pops, nus, frozen=None, rho=None):
    """
    Build the heterozygosity and LD drift transition matrices, for a given
    number of populations and relative population sizes.
    """
    Dh = Matrices.drift_h(num_pops, nus, frozen=frozen)
    if rho is not None:
        num_stats = len(Util.ld_names(num_pops))
        Dld = csc_matrix((num_stats, num_stats))
        for i in range(num_pops):
            # frozen populations have no drift
            if frozen is not None and frozen[i]:
                continue
            key = ("drift", num_pops, i)
            if key not in _matrix_cache:
                sizes = [np.inf] * num_pops
                sizes[i] = 1.0
                D = Matrices.drift_ld(num_pops, sizes)
                D.eliminate_zeros()
                _matrix_cache[key] = D
            Dld = Dld + _matrix_cache[key] / nus[i]
    else:
        Dld = None
    return Dh, Dld


def mutation(num_pops, theta, frozen=None, selfing=None, rho=None):
    """
    Build the mutation matrices for a given number of populations and theta.
    `rho` is provided to check if we need to build the mutation transition
    matrix for LD statistics. If it is None, we assume we are only working
    with single-locus statistics.
    """
    ### mutation for ld also has dependence on H
    Uh = Matrices.mutation_h(num_pops, theta, frozen=frozen, selfing=selfing)
    if rho is not None:
        num_ld, num_h = len(Util.ld_names(num_pops)), len(Util.het_names(num_pops))
        Uld = csc_matrix((num_ld, num_h))
        for i in range(num_pops):
            # frozen populations have no new mutations
            if frozen is not None and frozen[i]:
                continue
            key = ("mutation", num_pops, i)
            if key not in _matrix_cache:
                # theta = 1 in population i and 0 in the others
                U = Matrices.mutation_ld(
                    num_pops, 1.0, frozen=[j != i for j in range(num_pops)]
                )
                U.eliminate_zeros()
                _matrix_cache[key] = U
            # as in mutation_ld, theta is scaled by 1 - selfing / 2
            s = 0 if selfing is None or selfing[i] is None else selfing[i]
            Uld = Uld + theta * (1 - s / 2.0) * _matrix_cache[key]
    else:
        Uld = None
    return Uh, Uld


def recombination(num_pops, rho=0.0, frozen=None, selfing=None):
    """
    Build the recombination transition matrices for the given number of
    populations.
    """
    if np.isscalar(rho):
        R = Matrices.recombination(num_pops, rho, frozen=frozen, selfing=selfing)
    else:
        R = [
            Matrices.recombination(num_pops, r, frozen=frozen, selfing=selfing)
            for r in rho
        ]
    return R


def migration(num_pops, m, frozen=None, rho=None):
    """
    Build the migration transition matrices for the given number of populations
    and migration matrix m.
    """
    # copy m, as migration_h sets the rates to and from frozen populations to zero
    m = np.array(m, dtype=float)
    Mh = Matrices.migration_h(num_pops, m, frozen=frozen)
    if rho is not None:
        num_stats = len(Util.ld_names(num_pops))
        Mld = csc_matrix((num_stats, num_stats))
        for i in range(num_pops):
            for j in range(num_pops):
                # there is no migration to or from frozen populations
                if m[i, j] == 0 or (frozen is not None and (frozen[i] or frozen[j])):
                    continue
                key = ("migration", num_pops, i, j)
                if key not in _matrix_cache:
                    rates = np.zeros((num_pops, num_pops))
                    rates[i, j] = 1.0
                    _matrix_cache[key] = Matrices.migration_ld(num_pops, rates)
                Mld = Mld + m[i, j] * _matrix_cache[key]
    else:
        Mld = None
    return Mh, Mld


##
## Integration routines
##


def integrate(
    Y,
    nu,
    T,
    dt=None,
    dt_fac=0.1,
    theta=0.001,
    rho=None,
    m=None,
    num_pops=None,
    selfing=None,
    frozen=None,
    adapt_dt=False,
):
    if num_pops == None:
        num_pops = len(nu)

    # the LD statistics for a single rho are handled as a list of length one
    h = Y[-1]
    ys = Y[:-1]
    rhos = [] if rho is None else [rho] if np.isscalar(rho) else rho

    if callable(nu):
        nus = nu(0)
    else:
        nus = [float(nu_pop) for nu_pop in nu]

    Uh, Uld = mutation(num_pops, theta, frozen=frozen, selfing=selfing, rho=rho)
    # The LD statistics for all rho are integrated as one system, with a
    # block-diagonal transition matrix that has one block for each rho, so that
    # the matrices are built and factorized once for all rho. The blocks differ
    # only in the recombination matrices on their diagonals.
    num_rhos = len(rhos)
    if num_rhos > 0:
        R1 = recombination(num_pops, rho=1.0, frozen=frozen, selfing=selfing)
        R = block_diag([r * R1 for r in rhos], format="csc")
        y = np.concatenate(ys)
    else:
        y = None
    with_migration = num_pops > 1 and m is not None and np.any(np.array(m) != 0)
    if with_migration:
        Mh, Mld = migration(num_pops, m, frozen=frozen, rho=rho)

    # The transition matrices are rebuilt when the population sizes change, and
    # solvers holds the Crank-Nicolson matrices for the two most recent step
    # lengths dt used with the current sizes (with adapt_dt, a step and its half).
    # Older ones are dropped, as the factorizations can take a lot of memory.
    nus_last = None
    solvers = {}

    def step(h, y, t, dt):
        # takes one step of length dt from time t
        nonlocal nus, nus_last, Ab_h, Ab_ld, solvers
        if callable(nu):
            nus = nu(t + dt / 2.0)
        if nus != nus_last:
            Dh, Dld = drift(num_pops, nus, frozen=frozen, rho=rho)
            Ab_h = Dh + Mh if with_migration else Dh
            if num_rhos > 0:
                B = (Dld + Mld if with_migration else Dld).tocsc()
                # the block-diagonal matrix with B in each of the num_rhos blocks,
                # built directly from the CSC arrays of B
                offsets = np.arange(num_rhos)[:, None]
                data = np.tile(B.data, num_rhos)
                indices = (B.indices + B.shape[0] * offsets).ravel()
                indptr = np.append((B.indptr[:-1] + B.nnz * offsets).ravel(), len(data))
                size = B.shape[0] * num_rhos
                Ab_ld = csc_matrix((data, indices, indptr), shape=(size, size)) + R
            solvers = {}
            nus_last = copy.copy(nus)
        if dt not in solvers:
            if len(solvers) == 2:
                del solvers[next(iter(solvers))]
            Ab1_h = np.eye(Ab_h.shape[0]) + dt / 2.0 * Ab_h
            Ab2_h = np.linalg.inv(np.eye(Ab_h.shape[0]) - dt / 2.0 * Ab_h)
            if num_rhos > 0:
                I_ld = identity(Ab_ld.shape[0], format="csc")
                Ab1_ld = I_ld + dt / 2.0 * Ab_ld
                Ab2_ld = factorized(I_ld - dt / 2.0 * Ab_ld)
            else:
                Ab1_ld = Ab2_ld = None
            solvers[dt] = (Ab1_h, Ab2_h, Ab1_ld, Ab2_ld)
        Ab1_h, Ab2_h, Ab1_ld, Ab2_ld = solvers[dt]

        # h
        h_new = Ab2_h.dot(Ab1_h.dot(h) + dt * Uh)

        # ld: with Ab_ld the LD transition matrix, the LD statistics follow
        # dy/dt = Ab_ld y + Uld h, and the Crank-Nicolson step is
        # y_new = (I - dt/2 Ab_ld)^-1 [(I + dt/2 Ab_ld) y + dt Uld (h + h_new) / 2]
        if num_rhos > 0:
            mutation_ld = dt * Uld.dot((h + h_new) / 2)
            y = Ab2_ld(Ab1_ld.dot(y) + np.tile(mutation_ld, num_rhos))
        return h_new, y

    Ab_h = Ab_ld = None
    dt_max = T * dt_fac
    # with adapt_dt, the steps have length dt_max / 2^k, so that the
    # Crank-Nicolson matrices for each length are reused
    k = 0
    t = 0
    while t < T:
        dt = dt_max * 0.5**k
        if t + dt > T:
            dt = T - t
        if not adapt_dt:
            h, y = step(h, y, t, dt)
        else:
            # compare one step with two half steps, and retry with a shorter step
            # if they disagree
            h_full, y_full = step(h, y, t, dt)
            h_half, y_half = step(h, y, t, dt / 2)
            h_half, y_half = step(h_half, y_half, t + dt / 2, dt / 2)
            # The steps are second order, so the error of the two half steps is
            # about a third of their difference from the full step. Each of h and
            # the LD statistics for each rho is compared relative to its own
            # largest entry, as they differ in scale.
            err = 0
            ys_full = np.split(y_full, num_rhos) if num_rhos > 0 else []
            ys_half = np.split(y_half, num_rhos) if num_rhos > 0 else []
            for full, half in zip([h_full] + ys_full, [h_half] + ys_half):
                scale = np.max(np.abs(half))
                if scale > 0:
                    diff = np.abs(half - full)
                    tol = 3 * (1e-6 * scale + 1e-4 * np.abs(half))
                    err = max(err, np.max(diff / tol))
            if err > 1 and k < 10:
                # the error scales with dt^3, so we shorten the step by enough
                # powers of two to reduce it below the tolerance
                k = int(min(10, k + max(1, np.ceil(np.log2(err) / 3))))
                continue
            if err > 1:
                warnings.warn(
                    "Adaptive time steps reached their minimum length without "
                    "meeting the error tolerance. Carefully check results. "
                    "Discontinuities (e.g., a piecewise model) can be handled by "
                    "splitting the epochs."
                )
            h, y = h_half, y_half
            # doubling the step multiplies the error by about 8
            if 8 * err < 1 and k > 0:
                k -= 1
        t += dt

    Y[-1] = h
    if num_rhos > 0:
        Y[:-1] = np.split(y, num_rhos)

    return Y


##
## Functions to get the steady state solution for given parameters, including
## migration rates which must connect all populations.
##


def _path_exists(m, i, j):
    """
    Using a breadth-first approach.
    """
    if i == j:
        return True
    n, _ = np.shape(m)
    visited = [False for _ in range(n)]
    visited[i] = True
    traversal = []
    traversal.insert(0, i)
    while len(traversal) > 0:
        i = traversal.pop()
        for k in range(n):
            if m[i][k] > 0:
                if k == j:
                    return True
                if visited[k] == False:
                    visited[k] = True
                    traversal.insert(0, k)
    return False


def _connected_migration_matrix(m):
    """
    Tests if there is a path connecting any two lineages drawn under a given
    migration matrix. This occurs if there is at least one single-direction
    path between all pairs of populations, or if there is exactly one "sink"
    population, but not more. This ensures that a coalescence will occur in
    finite time given any sampling configuration.

    There is surely a more efficient way to test this.
    """
    n0, n1 = np.shape(m)
    if n0 != n1:
        raise ValueError("badly shaped migration matrix")
    if np.min(m) < 0:
        raise ValueError("migration rates cannot be negative")

    # keep track of connections
    c = np.eye(n0, dtype=int)
    all_connected = True
    for pair in itertools.combinations(range(n0), 2):
        if _path_exists(m, pair[0], pair[1]):
            c[pair[0], pair[1]] = 1
        if _path_exists(m, pair[1], pair[0]):
            c[pair[1], pair[0]] = 1
        if c[pair[0], pair[1]] + c[pair[1], pair[0]] == 0:
            all_connected = False
    if all_connected:
        return True
    else:
        # check if exactly one sink from all populations exists
        if np.sum(np.sum(c, axis=1) == n0):
            return True


def steady_state(nus, m=None, rho=None, theta=0.001, selfing_rate=None):
    """
    Returns the steady state for given relative population sizes, recombination
    and mutation rates, selfing rates, and migration matrix (if more than 1
    populations). Returned as a list of LD and pairwise diversity statistics
    that can be passed to `moments.LD.LDstats()`.

    :param nus: List of relative population sizes. For all population sizes to
        be equal and equal to Ne, specify all population sizes as 1.
    :param m: An nxn migration matrix, where n is the number of populations.
        Migration must allow all sampled lineages to coalesce in finite time,
        so that populations must be connected via migration. This is unused
        when there is a single population given by `nus`.
    :param rho: The population size-scaled recombination rate, or list of rates, 4*Ne*r.
    :param theta: The population size-scaled mutation rate, 4*Ne*u.
    :param selfing_rate: List of selfing rates, with same length as `nus`. If
        not given, we assume selfing rates are 0 in each population.
    """
    if len(nus) == 1:
        m = np.zeros((1, 1))
    if len(np.shape(m)) != 2 or np.shape(m)[0] != np.shape(m)[1]:
        raise ValueError("migration matrix must be square")
    elif np.shape(m)[0] != len(nus):
        raise ValueError("migration matrix must have same number of populations as nus")
    if not _connected_migration_matrix(m):
        raise ValueError("migration matrix must have finite coalescence time")
    n = np.shape(m)[0]

    if rho is not None:
        if np.isscalar(rho) and rho < 0:
            raise ValueError("recombination rate cannot be negative")
        elif not np.isscalar(rho):
            for r in rho:
                if r < 0:
                    raise ValueError("recombination rate cannot be negative")
    if theta <= 0:
        raise ValueError("mutation rate must be positive")

    if len(nus) != n:
        raise ValueError("mismatch number of population sizes")
    if np.any([nu <= 0 for nu in nus]):
        raise ValueError("relative population sizes must be positive")

    if selfing_rate is None:
        selfing_rate = [0 for _ in range(n)]
    elif not hasattr(selfing_rate, "__len__") or len(selfing_rate) != n:
        raise ValueError("selfing rates must be given as list")
    else:
        for f in selfing_rate:
            if f < 0 or f > 1:
                raise ValueError("selfing rates must be between 0 and 1")

    # get the n-population steady state of heterozygosity statistics
    Mh = Matrices.migration_h(n, m)
    Dh = Matrices.drift_h(n, nus)
    Uh = Matrices.mutation_h(n, theta, selfing=selfing_rate)
    h_ss = np.linalg.inv(Mh + Dh).dot(-Uh)

    # get the n-population steady state of LD statistics
    if rho is None:
        return [h_ss]

    def two_pop_ld_ss(nus, m, theta, rho, selfing_rate, h_ss):
        U = Matrices.mutation_ld(n, theta, selfing=selfing_rate)
        R = Matrices.recombination(n, rho, selfing=selfing_rate)
        D = Matrices.drift_ld(n, nus)
        M = Matrices.migration_ld(n, m)
        return factorized(D + R + M)(-U.dot(h_ss))

    if np.isscalar(rho):
        y_ss = two_pop_ld_ss(nus, m, theta, rho, selfing_rate, h_ss)
        return [y_ss, h_ss]

    y_ss = []
    for r in rho:
        y_ss.append(two_pop_ld_ss(nus, m, theta, r, selfing_rate, h_ss))
    return y_ss + [h_ss]
