"""Distances between one-dimensional changepoints."""

import numpy as np


def nearest_distances(points, reference):
    """Return the distance from each point to its nearest reference point."""
    # Partitions need not arrive sorted. Only the two neighbors of an
    # insertion point can minimize the distance, including at the ends.
    points = np.asarray(points)
    reference = np.sort(reference)
    idx = np.searchsorted(reference, points)
    left = reference[np.maximum(idx - 1, 0)]
    right = reference[np.minimum(idx, len(reference) - 1)]

    # Keep integer differences exact, but subtract floating inputs with
    # at least double precision, as in scipy.spatial.distance.cdist.
    dtype = np.result_type(points, reference)
    if dtype.kind == "f":
        dtype = np.promote_types(dtype, np.float64)

    def distance(other):
        # Order the operands to avoid wrapping unsigned indices at either end.
        return np.subtract(
            np.maximum(points, other), np.minimum(points, other), dtype=dtype
        )

    return np.minimum(distance(left), distance(right)).astype(float)
