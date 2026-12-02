import numpy as np
cimport numpy as np

#--------------------------------------------
# Jackknife extrapolations :
# used for the moment closure under selection
# to extrapolate the Phi_(n+1) and Phi_(n+2)
# from the Phi_n.
#--------------------------------------------

def python2round(float f):
    if round(f + 1) - round(f) != 1:
        return f + abs(f) / f * 0.5
    return round(f)

# The choice i' in n samples that best approximates the frequency of \i/(n + 1) is i*n / (n + 1)
cpdef int index_bis(int i, int n):
    # i and n are C ints. Multiply in double so i*n does not wrap.
    return int(min(max(python2round(<double>i * n / (n + 1.0)), 2), n-2))


class ThreeColumnJackknife(object):
    """Three nonzero jackknife weights per row.

    weights[i, 0], weights[i, 1], weights[i, 2] sit in columns
    ibis[i] - 1, ibis[i], and ibis[i] + 1. Every other column is zero.
    gamma = 0 and gamma != 0 both read this object.
    """

    def __init__(self, ibis, weights):
        self.ibis = ibis
        self.weights = weights

    def __getitem__(self, key):
        row, col = key
        center = self.ibis[row]
        if col == center - 1:
            return self.weights[row, 0]
        if col == center:
            return self.weights[row, 1]
        if col == center + 1:
            return self.weights[row, 2]
        return 0.0


# Compute the order 3 Jackknife extrapolation coefficients for 1 jump (Phi_n -> Phi_(n+1))
cpdef calcJK13(int n):
    cdef int i, ibis
    cdef np.ndarray[np.int32_t, ndim = 1] centers = np.empty(n, dtype=np.int32)
    cdef np.ndarray[np.float64_t, ndim = 2] weights = np.empty((n, 3), dtype=float)
    for i in range(n):
        ibis = index_bis(i + 1, n) - 1
        centers[i] = ibis
        weights[i, 0] = (1.+n) * (4.+(1.+i)**2*(6.+5.*n+n**2)-(i+1.)*(14.+9.*n+n**2)-(4.+n)*(-5.-n+2.*(i+1.)*(2.+n))*(ibis+1.)
                    +(12.+7.*n+n**2)*(ibis+1.)**2) / (2.+n) / (3.+n) / (4.+n) / 2.
        weights[i, 1] = -(1.+n) * ((2.+i)*(2.+n)*(-6.-n+(i+1.)*(3.+n))-2.*(4.+n)*(-1.+(i+1.)*(2.+n))*(ibis+1.)
                  +(12.+7.*n+n**2)*(ibis+1.)**2) / (2.+n) / (3.+n) / (4.+n)
        weights[i, 2] = (1.+n) * ((2.+i)*(2.+n)*(-2.+(i+1.)*(3.+n))-(4.+n)*(1.+n+2.*(i+1.)*(2.+n))*(ibis+1.)
                    +(12.+7.*n+n**2)*(ibis+1.)**2) / (2.+n) / (3.+n) / (4.+n) / 2.
    return ThreeColumnJackknife(centers, weights)


# Compute the order 3 Jackknife extrapolation coefficients for 2 jumps (Phi_n -> Phi_(n+2))
cpdef calcJK23(int n):
    cdef int i, ibis
    cdef np.ndarray[np.int32_t, ndim = 1] centers = np.empty(n + 1, dtype=np.int32)
    cdef np.ndarray[np.float64_t, ndim = 2] weights = np.empty((n + 1, 3), dtype=float)
    for i in range(n + 1):
        ibis = index_bis(i + 1, n) - 1
        if i == n - 1 or i == n:
            ibis = n - 3
        centers[i] = ibis
        weights[i, 0] = (1.+n) * (12.+(1.+i)**2*(6.+5.*n+n**2)-(i+1.)*(22.+13.*n+n**2)-(5.+n)*(-8.-n+2.*(i+1.)*(2.+n))*(ibis+1.)
                    +(20.+9.*n+n**2)*(ibis+1.)**2) / (3.+n) / (4.+n) / (5.+n) / 2.
        weights[i, 1] = -(1.+n) * ((2.+i)*(2.+n)*(-9.-n+(i+1.)*(3.+n))-2.*(5.+n)*(-2.+(i+1.)*(2.+n))*(ibis+1.)
                  +(20.+9.*n+n**2)*(ibis+1.)**2) / (3.+n) / (4.+n) / (5.+n)
        weights[i, 2] = (1.+n) * ((2.+i)*(2.+n)*(-4.+(i+1.)*(3.+n))-(5.+n)*(n+2.*(i+1.)*(2.+n))*(ibis+1.)
                    +(20.+9.*n+n**2)*(ibis+1.)**2) / (3.+n) / (4.+n) / (5.+n) / 2.
    return ThreeColumnJackknife(centers, weights)
