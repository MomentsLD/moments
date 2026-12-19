import numpy as np
import scipy as sp
from scipy.sparse import linalg
import moments.Spectrum_mod
from . import Numerics
import LinearSystem_1D as ls1
import Tridiag_solve as ts
from . import Integration
import warnings

# ------------------------------------------------------------------------------
# Functions for the computation of the Phi-moments for multidimensional models
# without migrations:
# we integrate the ode system on the Phi_n(i) to compute their evolution
# we write it (and solve it) as an approximated linear system:
#       Phi_n' = Bn(N) + (1/(4N)Dn + S1n + S2n)Phi_n
# where :
#       N is the total population size
#       Bn(N) is the mutation source term
#       1/(4N)Dn is the drift effect matrix
#       S1n is the selection matrix for h = 0.5
#       S2n is the effect of h != 0.5
# ------------------------------------------------------------------------------

# -----------------------------------
# functions to compute the matrices-
# -----------------------------------


# Mutations
def _calcB(dims, u):
    # u is a list of mutation rates in each population
    # allows for different mutation rates in different pops
    B = np.zeros(dims)
    for k in range(len(dims)):
        ind = np.zeros(len(dims), dtype="int")
        ind[k] = int(1)
        tp = tuple(ind)
        B[tp] = (dims[k] - 1) * u[k]
    return B


# ----------------------------------
# updates for the time integration-
# ----------------------------------
# we solve a system like PX = QY
# step 1 functions correspond to the QY computation
# and step 2 to the resolution of PX = Y'


# 2D
# step 1
def _ud1_2pop_1(sfs, Q):
    sfs = Q[0].dot(sfs)
    return sfs


def _ud1_2pop_2(sfs, Q):
    sfs = Q[1].dot(sfs.transpose()).transpose()
    return sfs


# step 2
def _ud2_2pop_1(sfs, slv):
    for i in range(int(sfs.shape[1])):
        sfs[:, i] = slv[0](sfs[:, i])
    return sfs


def _ud2_2pop_2(sfs, slv):
    for i in range(int(sfs.shape[0])):
        sfs[i, :] = slv[1](sfs[i, :])
    return sfs


# for 3D, 4D and 5D cases, each couple of directions are coded separately to simplify the permutations...
# ------------------------------
# 3D
# step 1


def _ud1_3pop_1(sfs, Q):
    dims = sfs.shape
    dim2 = np.prod(dims[1::])
    sfs = Q[0].dot(sfs.reshape(dims[0], dim2)).reshape(dims)
    return sfs


def _ud1_3pop_2(sfs, Q):
    Q = [Q[1]]
    sfs = _ud1_3pop_1(np.transpose(sfs, (1, 0, 2)), Q)
    return np.transpose(sfs, (1, 0, 2))


def _ud1_3pop_3(sfs, Q):
    Q = [Q[2]]
    sfs = _ud1_3pop_1(np.transpose(sfs, (2, 1, 0)), Q)
    return np.transpose(sfs, (2, 1, 0))


# step 2
def _ud2_3pop_1(sfs, slv):
    for i in range(int(sfs.shape[2])):
        for j in range(int(sfs.shape[1])):
            sfs[:, j, i] = slv[0](sfs[:, j, i])
    return sfs


def _ud2_3pop_2(sfs, slv):
    for i in range(int(sfs.shape[2])):
        for j in range(int(sfs.shape[0])):
            sfs[j, :, i] = slv[1](sfs[j, :, i])
    return sfs


def _ud2_3pop_3(sfs, slv):
    for i in range(int(sfs.shape[1])):
        for j in range(int(sfs.shape[0])):
            sfs[j, i, :] = slv[2](sfs[j, i, :])
    return sfs


# ------------------------------
# 4D
# step 1
def _ud1_4pop_1(sfs, Q):
    return _ud1_3pop_1(sfs, Q)


def _ud1_4pop_2(sfs, Q):
    Q = [Q[1]]
    sfs = _ud1_4pop_1(np.transpose(sfs, (1, 0, 2, 3)), Q)
    return np.transpose(sfs, (1, 0, 2, 3))


def _ud1_4pop_3(sfs, Q):
    Q = [Q[2]]
    sfs = _ud1_4pop_1(np.transpose(sfs, (2, 1, 0, 3)), Q)
    return np.transpose(sfs, (2, 1, 0, 3))


def _ud1_4pop_4(sfs, Q):
    Q = [Q[3]]
    sfs = _ud1_4pop_1(np.transpose(sfs, (3, 1, 2, 0)), Q)
    return np.transpose(sfs, (3, 1, 2, 0))


# step 2
def _ud2_4pop_1(sfs, slv):
    for i in range(int(sfs.shape[1])):
        for j in range(int(sfs.shape[2])):
            for k in range(int(sfs.shape[3])):
                sfs[:, i, j, k] = slv[0](sfs[:, i, j, k])
    return sfs


def _ud2_4pop_2(sfs, slv):
    for i in range(int(sfs.shape[0])):
        for j in range(int(sfs.shape[2])):
            for k in range(int(sfs.shape[3])):
                sfs[i, :, j, k] = slv[1](sfs[i, :, j, k])
    return sfs


def _ud2_4pop_3(sfs, slv):
    for i in range(int(sfs.shape[0])):
        for j in range(int(sfs.shape[1])):
            for k in range(int(sfs.shape[3])):
                sfs[i, j, :, k] = slv[2](sfs[i, j, :, k])
    return sfs


def _ud2_4pop_4(sfs, slv):
    for i in range(int(sfs.shape[0])):
        for j in range(int(sfs.shape[1])):
            for k in range(int(sfs.shape[2])):
                sfs[i, j, k, :] = slv[3](sfs[i, j, k, :])
    return sfs


# ------------------------------
# 5D
# step 1


def _ud1_5pop_1(sfs, Q):
    return _ud1_3pop_1(sfs, Q)


def _ud1_5pop_2(sfs, Q):
    Q = [Q[1]]
    sfs = _ud1_5pop_1(np.transpose(sfs, (1, 0, 2, 3, 4)), Q)
    return np.transpose(sfs, (1, 0, 2, 3, 4))


def _ud1_5pop_3(sfs, Q):
    Q = [Q[2]]
    sfs = _ud1_5pop_1(np.transpose(sfs, (2, 1, 0, 3, 4)), Q)
    return np.transpose(sfs, (2, 1, 0, 3, 4))


def _ud1_5pop_4(sfs, Q):
    Q = [Q[3]]
    sfs = _ud1_5pop_1(np.transpose(sfs, (3, 1, 2, 0, 4)), Q)
    return np.transpose(sfs, (3, 1, 2, 0, 4))


def _ud1_5pop_5(sfs, Q):
    Q = [Q[4]]
    sfs = _ud1_5pop_1(np.transpose(sfs, (4, 1, 2, 3, 0)), Q)
    return np.transpose(sfs, (4, 1, 2, 3, 0))


# step 2
def _ud2_5pop_1(sfs, slv):
    for i in range(int(sfs.shape[1])):
        for j in range(int(sfs.shape[2])):
            for k in range(int(sfs.shape[3])):
                for l in range(int(sfs.shape[4])):
                    sfs[:, i, j, k, l] = slv[0](sfs[:, i, j, k, l])
    return sfs


def _ud2_5pop_2(sfs, slv):
    for i in range(int(sfs.shape[0])):
        for j in range(int(sfs.shape[2])):
            for k in range(int(sfs.shape[3])):
                for l in range(int(sfs.shape[4])):
                    sfs[i, :, j, k, l] = slv[1](sfs[i, :, j, k, l])
    return sfs


def _ud2_5pop_3(sfs, slv):
    for i in range(int(sfs.shape[0])):
        for j in range(int(sfs.shape[1])):
            for k in range(int(sfs.shape[3])):
                for l in range(int(sfs.shape[4])):
                    sfs[i, j, :, k, l] = slv[2](sfs[i, j, :, k, l])
    return sfs


def _ud2_5pop_4(sfs, slv):
    for i in range(int(sfs.shape[0])):
        for j in range(int(sfs.shape[1])):
            for k in range(int(sfs.shape[2])):
                for l in range(int(sfs.shape[4])):
                    sfs[i, j, k, :, l] = slv[3](sfs[i, j, k, :, l])
    return sfs


def _ud2_5pop_5(sfs, slv):
    for i in range(int(sfs.shape[0])):
        for j in range(int(sfs.shape[1])):
            for k in range(int(sfs.shape[2])):
                for l in range(int(sfs.shape[3])):
                    sfs[i, j, k, l, :] = slv[4](sfs[i, j, k, l, :])
    return sfs


# neutral case step 2 (tridiag solver)
# 2D
def _udn2_2pop_1(sfs, A, Di, C):
    for i in range(int(sfs.shape[1])):
        sfs[:, i] = ts.solve(A[0], Di[0], C[0], sfs[:, i])
    return sfs


def _udn2_2pop_2(sfs, A, Di, C):
    for i in range(int(sfs.shape[0])):
        sfs[i, :] = ts.solve(A[1], Di[1], C[1], sfs[i, :])
    return sfs


# 3D
def _udn2_3pop_1(sfs, A, Di, C):
    for i in range(int(sfs.shape[2])):
        for j in range(int(sfs.shape[1])):
            sfs[:, j, i] = ts.solve(A[0], Di[0], C[0], sfs[:, j, i])
    return sfs


def _udn2_3pop_2(sfs, A, Di, C):
    for i in range(int(sfs.shape[2])):
        for j in range(int(sfs.shape[0])):
            sfs[j, :, i] = ts.solve(A[1], Di[1], C[1], sfs[j, :, i])
    return sfs


def _udn2_3pop_3(sfs, A, Di, C):
    for i in range(int(sfs.shape[1])):
        for j in range(int(sfs.shape[0])):
            sfs[j, i, :] = ts.solve(A[2], Di[2], C[2], sfs[j, i, :])
    return sfs


# 4D
def _udn2_4pop_1(sfs, A, Di, C):
    for i in range(int(sfs.shape[1])):
        for j in range(int(sfs.shape[2])):
            for k in range(int(sfs.shape[3])):
                sfs[:, i, j, k] = ts.solve(A[0], Di[0], C[0], sfs[:, i, j, k])
    return sfs


def _udn2_4pop_2(sfs, A, Di, C):
    for i in range(int(sfs.shape[0])):
        for j in range(int(sfs.shape[2])):
            for k in range(int(sfs.shape[3])):
                sfs[i, :, j, k] = ts.solve(A[1], Di[1], C[1], sfs[i, :, j, k])
    return sfs


def _udn2_4pop_3(sfs, A, Di, C):
    for i in range(int(sfs.shape[0])):
        for j in range(int(sfs.shape[1])):
            for k in range(int(sfs.shape[3])):
                sfs[i, j, :, k] = ts.solve(A[2], Di[2], C[2], sfs[i, j, :, k])
    return sfs


def _udn2_4pop_4(sfs, A, Di, C):
    for i in range(int(sfs.shape[0])):
        for j in range(int(sfs.shape[1])):
            for k in range(int(sfs.shape[2])):
                sfs[i, j, k, :] = ts.solve(A[3], Di[3], C[3], sfs[i, j, k, :])
    return sfs


# 5D
def _udn2_5pop_1(sfs, A, Di, C):
    for i in range(int(sfs.shape[1])):
        for j in range(int(sfs.shape[2])):
            for k in range(int(sfs.shape[3])):
                for l in range(int(sfs.shape[4])):
                    sfs[:, i, j, k, l] = ts.solve(A[0], Di[0], C[0], sfs[:, i, j, k, l])
    return sfs


def _udn2_5pop_2(sfs, A, Di, C):
    for i in range(int(sfs.shape[0])):
        for j in range(int(sfs.shape[2])):
            for k in range(int(sfs.shape[3])):
                for l in range(int(sfs.shape[4])):
                    sfs[i, :, j, k, l] = ts.solve(A[1], Di[1], C[1], sfs[i, :, j, k, l])
    return sfs


def _udn2_5pop_3(sfs, A, Di, C):
    for i in range(int(sfs.shape[0])):
        for j in range(int(sfs.shape[1])):
            for k in range(int(sfs.shape[3])):
                for l in range(int(sfs.shape[4])):
                    sfs[i, j, :, k, l] = ts.solve(A[2], Di[2], C[2], sfs[i, j, :, k, l])
    return sfs


def _udn2_5pop_4(sfs, A, Di, C):
    for i in range(int(sfs.shape[0])):
        for j in range(int(sfs.shape[1])):
            for k in range(int(sfs.shape[2])):
                for l in range(int(sfs.shape[4])):
                    sfs[i, j, k, :, l] = ts.solve(A[3], Di[3], C[3], sfs[i, j, k, :, l])
    return sfs


def _udn2_5pop_5(sfs, A, Di, C):
    for i in range(int(sfs.shape[0])):
        for j in range(int(sfs.shape[1])):
            for k in range(int(sfs.shape[2])):
                for l in range(int(sfs.shape[3])):
                    sfs[i, j, k, l, :] = ts.solve(A[4], Di[4], C[4], sfs[i, j, k, l, :])
    return sfs


# sfs update
def _update_step1(sfs, Q):
    assert len(Q) == len(sfs.shape)
    for i in range(len(sfs.shape)):
        sfs = eval("_ud1_" + str(len(sfs.shape)) + "pop_" + str(i + 1) + "(sfs, Q)")
    return sfs


def _update_step2(sfs, slv):
    assert len(slv) == len(sfs.shape)
    for i in range(len(sfs.shape)):
        sfs = eval("_ud2_" + str(len(sfs.shape)) + "pop_" + str(i + 1) + "(sfs, slv)")
    return sfs


def _update_step2_neutral(sfs, A, Di, C):
    assert len(A) == len(sfs.shape)
    for i in range(len(sfs.shape)):
        sfs = eval(
            "_udn2_" + str(len(sfs.shape)) + "pop_" + str(i + 1) + "(sfs, A, Di, C)"
        )
    return sfs


def integrate_nomig(
    sfs0,
    Npop,
    tf,
    dt_fac=0.1,
    gamma=None,
    h=None,
    overdominance=None,
    theta=1.0,
    adapt_dt=False,
    finite_genome=False,
    theta_fd=None,
    theta_bd=None,
    frozen=[False],
):
    """
    Integrate the SFS data array, without migration between populations.

    If we integrate under the finite genome model (i.e. with recurrent/reversible
    mutations), theta_fd and theta_bd can be provided. If they are not given, we
    assume equal forward and backward mutation rates, equal to theta.

    :param sfs0: SFS data for p populations, as a p-dimensional array.
    :param Npop: Relative population sizes (relative to some effective size Ne),
        provided as a vector N = [N1,...,Np]. This can be given as a function that
        returns such a vector, allowing for user-defined time-dependent size
        functions.
    :param tf: Total simulation time in genetic time units (2Ne generations).
    :param dt_fac: Sets an upper bound for the time steps used in integration,
        relative to `tf`. A smaller value provides a more accurate solution when
        migration or selection are nonzero, but is slower as it would require
        more iterations.
    :param gamma: Scaled selection coefficients, which can be either a number
        or a vector gamma = [gamma1,...,gammap], allowing for different selection
        coefficients in each population. This can also be given as function
        returning a number or such a vector, allowing for selection coefficients
        to change over time.
    :param h: Dominance coefficients (h=1/2 implies additive selection). Can be
        given as a number or a vector h = [h1,...,hp], or a function that returns
        a number or vector of coefficients, allowing for dominance coefficients
        to change over time.
    :param overdominance: Scaled selection coefficient that is applied only to
        heterozygotes, in a selection system with fitnesses 1:1+s:1. Underdominance
        can be modeled by passing a negative value. Not that this is a symmetric
        under/over-dominance model, in which homozygotes for either the ancestral
        or derived allele have equal fitness. `gamma`, `h`, and `overdominance`
        can be combined (additively) to implement non-symmetric selection
        scenarios.
    :param theta: The population size-scaled mutation rate 4*Ne*u.
    :param finite_genome: If true, integrate under the finite genome (i.e.,
        reversible mutation) model.
    :param theta_fd: The forward scaled mutation rate 4*Ne*u. Only used with
        finite_genome as True.
    :param theta_bd: The backward scaled mutation rate 4*Ne*v. Only used with
        finite_genome as True.
    :param frozen: A list of length equal to the number of populations in the SFS,
        specifying which populations are frozen, such as ancient samples. A
        population indicated as frozen (by True) will have drift, selection,
        mutation, and migration to and from that population turned off.
    """

    sfs0 = np.array(sfs0)
    n = np.array(sfs0.shape) - 1
    num_pops = len(n)

    s, h, overdominance = Integration._make_array_sel_dom(
        num_pops, gamma, h, overdominance
    )

    Tmax = tf * 2.0
    dt = Tmax * dt_fac

    # dimensions of the sfs
    dims = np.array(n + np.ones(num_pops), dtype=int)

    u, v = Integration._set_up_mutation_rates(
        num_pops, theta, theta_fd, theta_bd, finite_genome
    )

    frozen = np.array(frozen)
    if np.any(frozen):
        u, v, Npop, s, _ = Integration._apply_frozen_pops(
            frozen, finite_genome, u, v, Npop, s
        )

    # parameters of the equation
    if callable(Npop):
        N = np.array(Npop(0))
    else:
        N = np.array(Npop)

    if np.any(N <= 0):
        raise ValueError("All population sizes must be positive")

    Nold = N.copy()
    # effective pop size for the integration
    Neff = N

    # drift
    vd = [ls1.calcD(np.array(dims[i])) for i in range(num_pops)]

    # selection
    if callable(s):
        s_new = s(0)
    else:
        s_new = s
    s_old = s_new.copy()
    if callable(h):
        h_new = h(0)
    else:
        h_new = h
    h_old = h_new.copy()
    if callable(overdominance):
        o_new = overdominance(0)
    else:
        o_new = overdominance
    o_old = o_new.copy()

    # Selection and dominance need the jackknife, so we only build those matrices
    # for populations where they can be nonzero. Neutral populations then work at
    # any sample size.
    with_sel = [
        callable(s) or callable(overdominance) or s_new[i] != 0 or o_new[i] != 0
        for i in range(num_pops)
    ]
    # selection matrices (additive, dominance, and under/over-dominance)
    sel_matrices = {
        i: ls1.selection_matrices(n[i]) for i in range(num_pops) if with_sel[i]
    }

    # mutations: with infinite sites, B is the vector of new mutations added in each
    # step. Like drift, the reversible mutation operator is tridiagonal along each
    # population's axis. vb holds these matrices, which are added to each
    # population's drift matrix below, so that mutations are part of the
    # Crank-Nicolson step.
    if finite_genome == False:
        B = _calcB(dims, u)
    else:
        vb = [ls1.calcB_FB(dims[i], u[i], v[i]) for i in range(len(n))]

    def step(sfs, t, dt):
        # Takes one time step from time t and returns the new spectrum and the
        # length of the step taken. That length is dt, unless the population sizes
        # are given by a function and change by more than half from the previous
        # step, in which case dt is halved (see the check below, which is skipped
        # with adapt_dt).
        nonlocal N, Nold, Neff, Neff_old, s_new, h_new, o_new
        nonlocal s_old, h_old, o_old
        nonlocal M, solvers
        if callable(Npop):
            N = np.array(Npop((t + dt) / 2.0))
            if np.any(N <= 0):
                raise ValueError("All population sizes must be positive")

            Neff = Numerics.compute_N_effective(Npop, 0.5 * t, 0.5 * (t + dt))
            n_iter_max = 10
            n_iter = 0
            acceptable_change = 0.5
            while not adapt_dt and np.max(np.abs(N - Nold) / Nold) > acceptable_change:
                if n_iter >= n_iter_max:
                    # failed to find timestep that kept population changes in check.
                    warnings.warn(
                        f"Large change in population size at time t = {t / 2:.2f} in "
                        f"integrate_nomig: from {Nold} to {N}, a relative change of "
                        f"{np.max(np.abs(N - Nold) / Nold):.2f}. Carefully check results. "
                        "Discontinuities (e.g., a piecewise model) can be handled by "
                        "splitting the epochs."
                    )
                    break
                dt /= 2
                N = np.array(Npop((t + dt) / 2.0))
                if np.any(N <= 0):
                    raise ValueError("All population sizes must be positive")

                Neff = Numerics.compute_N_effective(Npop, 0.5 * t, 0.5 * (t + dt))

                n_iter += 1

        if callable(s):
            s_new = s((t + dt / 2) / 2.0)
        if callable(h):
            h_new = h((t + dt / 2) / 2.0)
        if callable(overdominance):
            o_new = overdominance((t + dt / 2) / 2.0)

        # The matrices are rebuilt when any parameter changes, and solvers holds the
        # Crank-Nicolson matrices for the two most recent step lengths dt used with
        # the current parameters (with adapt_dt, a step and its half).
        if (
            M is None
            or (Neff_old != Neff).any()
            or (s_new != s_old).any()
            or (h_new != h_old).any()
            or (o_new != o_old).any()
        ):
            D = [1.0 / 4 / Neff[i] * vd[i] for i in range(num_pops)]
            if finite_genome:
                D = [D[i] + vb[i] for i in range(num_pops)]
            # drift, plus selection where it can be nonzero
            M = []
            for i in range(num_pops):
                if with_sel[i]:
                    S1, S2, S3 = sel_matrices[i]
                    M.append(
                        D[i]
                        + s_new[i] * h_new[i] * S1
                        + s_new[i] * (1 - 2.0 * h_new[i]) * S2
                        + h_new[i] * o_new[i] * S3
                    )
                else:
                    M.append(D[i])
            solvers = {}
        if dt not in solvers:
            if len(solvers) == 2:
                del solvers[next(iter(solvers))]
            # system inversion for backward scheme
            slv = [
                linalg.factorized(
                    sp.sparse.identity(dims[i], dtype="float", format="csc")
                    - dt / 2.0 * M[i]
                )
                for i in range(len(n))
            ]
            Q = [
                sp.sparse.identity(dims[i], dtype="float", format="csc")
                + dt / 2.0 * M[i]
                for i in range(len(n))
            ]
            solvers[dt] = (slv, Q)
        slv, Q = solvers[dt]

        # drift and selection (depends on the dimension)
        if len(n) == 1:
            if finite_genome == False:
                sfs = slv[0](Q[0].dot(sfs) + dt * B)
            else:
                sfs = slv[0](Q[0].dot(sfs))
        elif len(n) > 1:
            sfs = _update_step1(sfs, Q)
            if finite_genome == False:
                sfs = sfs + dt * B
            sfs = _update_step2(sfs, slv)
        Nold = N
        Neff_old = Neff
        s_old = s_new
        h_old = h_new
        o_old = o_new
        return sfs, dt

    # time loop:
    t = 0.0
    sfs = sfs0
    Neff_old = Neff
    M = None
    solvers = {}
    # with adapt_dt, steps have length dt_max / 2^k, so that the Crank-Nicolson
    # matrices for each length are reused while the parameters are constant
    k = 0
    while t < Tmax:
        dt_max = min(Integration.compute_dt(N, s=s_new, h=h_new), Tmax * dt_fac)
        dt = dt_max * 0.5**k if adapt_dt else dt_max
        if t + dt > Tmax:
            dt = Tmax - t
        if not adapt_dt:
            sfs, dt = step(sfs, t, dt)
        else:
            # compare one step with two half steps, and retry with a shorter step
            # if they disagree
            full, dt = step(sfs, t, dt)
            # warnings are only issued for the full step
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                half, _ = step(sfs, t, dt / 2)
                half, _ = step(half, t + dt / 2, dt / 2)
            accept, k = Integration._next_time_step(full, half, k)
            if not accept:
                continue
            sfs = half
        t += dt

    if finite_genome == False:
        return moments.Spectrum_mod.Spectrum(sfs)
    else:
        return moments.Spectrum_mod.Spectrum(sfs, mask_corners=False)


def integrate_neutral(
    sfs0,
    Npop,
    tf,
    dt_fac=0.1,
    theta=1.0,
    adapt_dt=False,
    finite_genome=False,
    theta_fd=None,
    theta_bd=None,
    frozen=[False],
):
    """
    Integrate the SFS data array, without migration between populations and
    no selection.

    If we integrate under the finite genome model (i.e. with recurrent/reversible
    mutations), theta_fd and theta_bd can be provided. If they are not given, we
    assume equal forward and backward mutation rates, equal to theta.

    :param sfs0: SFS data for p populations, as a p-dimensional array.
    :param Npop: Relative population sizes (relative to some effective size Ne),
        provided as a vector N = [N1,...,Np]. This can be given as a function that
        returns such a vector, allowing for user-defined time-dependent size
        functions.
    :param tf: Total simulation time in genetic time units (2Ne generations).
    :param dt_fac: Sets an upper bound for the time steps used in integration,
        relative to `tf`. A smaller value provides a more accurate solution when
        migration or selection are nonzero, but is slower as it would require
        more iterations.
    :param theta: The population size-scaled mutation rate 4*Ne*u.
    :param finite_genome: If true, integrate under the finite genome (i.e.,
        reversible mutation) model.
    :param theta_fd: The forward scaled mutation rate 4*Ne*u. Only used with
        finite_genome as True.
    :param theta_bd: The backward scaled mutation rate 4*Ne*v. Only used with
        finite_genome as True.
    :param frozen: A list of length equal to the number of populations in the SFS,
        specifying which populations are frozen, such as ancient samples. A
        population indicated as frozen (by True) will have drift, selection,
        mutation, and migration to and from that population turned off.
    """

    sfs0 = np.array(sfs0)
    n = np.array(sfs0.shape) - 1
    num_pops = len(n)

    Tmax = tf * 2.0
    dt = Tmax * dt_fac
    # dimensions of the sfs
    dims = np.array(n + np.ones(num_pops), dtype=int)

    u, v = Integration._set_up_mutation_rates(
        num_pops, theta, theta_fd, theta_bd, finite_genome
    )

    # if any populations are frozen, we set their population extremely large,
    # and mutations to zero in those pops
    frozen = np.array(frozen)
    if np.any(frozen):
        u, v, Npop, _, _ = Integration._apply_frozen_pops(
            frozen, finite_genome, u, v, Npop
        )

    # parameters of the equation
    if callable(Npop):
        N = np.array(Npop(0))
    else:
        N = np.array(Npop)

    if np.any(N <= 0):
        raise ValueError("All population sizes must be positive")

    Nold = N.copy()
    Neff = N

    # drift: the matrices are tridiagonal, so build them as sparse matrices and
    # take their diagonals for the tridiagonal solver
    vd = [ls1.calcD(dims[i]) for i in range(len(n))]
    diags = [(x.diagonal(-1), x.diagonal(0), x.diagonal(1)) for x in vd]

    # mutations: with infinite sites, B is the vector of new mutations added in each
    # step. Like drift, the reversible mutation operator is tridiagonal along each
    # population's axis. vb holds these matrices, which are added to each
    # population's drift matrix below, so that mutations are part of the
    # Crank-Nicolson step.
    if finite_genome == False:
        B = _calcB(dims, u)
    else:
        vb = [ls1.calcB_FB(dims[i], u[i], v[i]) for i in range(len(n))]

    def step(sfs, t, dt):
        # Takes one time step from time t and returns the new spectrum and the
        # length of the step taken. That length is dt, unless the population sizes
        # are given by a function and change by more than half from the previous
        # step, in which case dt is halved (see the check below, which is skipped
        # with adapt_dt).
        nonlocal N, Nold, Neff, Neff_old, solvers
        # we update the value of N if a function was provided as argument
        if callable(Npop):
            N = np.array(Npop((t + dt) / 2.0))
            if np.any(N <= 0):
                raise ValueError("All population sizes must be positive")

            Neff = Numerics.compute_N_effective(Npop, 0.5 * t, 0.5 * (t + dt))
            n_iter_max = 10
            n_iter = 0
            acceptable_change = 0.5
            while not adapt_dt and np.max(np.abs(N - Nold) / Nold) > acceptable_change:
                if n_iter >= n_iter_max:
                    # failed to find timestep that kept population changes in check.
                    warnings.warn(
                        f"Large change in population size at time t = {t / 2:.2f} in "
                        f"integrate_neutral: from {Nold} to {N}, a relative change of "
                        f"{np.max(np.abs(N - Nold) / Nold):.2f}. Carefully check results. "
                        "Discontinuities (e.g., a piecewise model) can be handled by "
                        "splitting the epochs."
                    )
                    break
                dt /= 2
                N = np.array(Npop((t + dt) / 2.0))
                if np.any(N <= 0):
                    raise ValueError("All population sizes must be positive")

                Neff = Numerics.compute_N_effective(Npop, 0.5 * t, 0.5 * (t + dt))

                n_iter += 1

        # solvers holds the factorized matrices for the two most recent step lengths
        # dt used with the current effective sizes (with adapt_dt, a step and its
        # half)
        if (Neff_old != Neff).any():
            solvers = {}
        if dt not in solvers:
            if len(solvers) == 2:
                del solvers[next(iter(solvers))]
            A = [-0.5 * dt / 4 / Neff[i] * diags[i][0] for i in range(len(n))]
            Di = [
                np.ones(dims[i]) - 0.5 * dt / 4 / Neff[i] * diags[i][1]
                for i in range(len(n))
            ]
            C = [-0.5 * dt / 4 / Neff[i] * diags[i][2] for i in range(len(n))]
            if finite_genome:
                for i in range(len(n)):
                    A[i] = A[i] - 0.5 * dt * vb[i].diagonal(-1)
                    Di[i] = Di[i] - 0.5 * dt * vb[i].diagonal(0)
                    C[i] = C[i] - 0.5 * dt * vb[i].diagonal(1)
            # system inversion for backward scheme
            for i in range(len(n)):
                ts.factor(A[i], Di[i], C[i])
            if len(n) > 1:
                # Q is tridiagonal, so we keep it sparse
                Q = [
                    sp.sparse.identity(dims[i], format="csc")
                    + 0.5 * dt * (1.0 / 4 / Neff[i] * vd[i])
                    for i in range(len(n))
                ]
                if finite_genome:
                    Q = [Q[i] + 0.5 * dt * vb[i] for i in range(len(n))]
            else:
                Q = None
            solvers[dt] = (A, Di, C, Q)
        A, Di, C, Q = solvers[dt]

        # drift (depends on the dimension)
        if len(n) == 1:
            # With P = I - dt/2 D and Q = I + dt/2 D = 2I - P, the step
            # P^-1 (Q sfs + b) equals P^-1 (2 sfs + b) - sfs, so Q is not needed.
            if finite_genome == False:
                sfs = ts.solve(A[0], Di[0], C[0], 2 * sfs + dt * B) - sfs
            else:
                sfs = ts.solve(A[0], Di[0], C[0], 2 * sfs) - sfs
        else:
            sfs = _update_step1(sfs, Q)
            if finite_genome == False:
                sfs = sfs + dt * B
            sfs = _update_step2_neutral(sfs, A, Di, C)
        Nold = N
        Neff_old = Neff
        return sfs, dt

    # time loop:
    t = 0.0
    sfs = sfs0
    Neff_old = Neff
    solvers = {}
    # with adapt_dt, steps have length dt_max / 2^k, so that the factorized
    # matrices for each length are reused while the population sizes are constant
    k = 0
    while t < Tmax:
        dt_max = min(Integration.compute_dt(N), Tmax * dt_fac)
        dt = dt_max * 0.5**k if adapt_dt else dt_max
        if t + dt > Tmax:
            dt = Tmax - t
        if not adapt_dt:
            sfs, dt = step(sfs, t, dt)
        else:
            # compare one step with two half steps, and retry with a shorter step
            # if they disagree
            full, dt = step(sfs, t, dt)
            # warnings are only issued for the full step
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                half, _ = step(sfs, t, dt / 2)
                half, _ = step(half, t + dt / 2, dt / 2)
            accept, k = Integration._next_time_step(full, half, k)
            if not accept:
                continue
            sfs = half
        t += dt

    if finite_genome == False:
        return moments.Spectrum_mod.Spectrum(sfs)
    else:
        return moments.Spectrum_mod.Spectrum(sfs, mask_corners=False)
