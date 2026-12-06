cimport numpy as np

cdef class ThreeColumnJackknife:
    cdef public np.ndarray ibis
    cdef public np.ndarray weights
    cdef np.int32_t[:] _centers
    cdef np.float64_t[:, :] _weights
    cdef inline double at(self, int row, int col):
        # Same three columns as __getitem__. Negative rows wrap, as a
        # NumPy index does, because some builders read row -1 with a zero factor.
        cdef int center = self._centers[row]
        if col == center - 1:
            return self._weights[row, 0]
        if col == center:
            return self._weights[row, 1]
        if col == center + 1:
            return self._weights[row, 2]
        return 0.0
