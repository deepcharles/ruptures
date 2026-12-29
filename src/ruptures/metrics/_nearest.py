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

    # Subtract in the original dtype before converting distances to floats.
    # Order the operands to avoid wrapping unsigned indices at either end.
    def distance(other):
        return np.maximum(points, other) - np.minimum(points, other)

    return np.minimum(distance(left), distance(right)).astype(float)
