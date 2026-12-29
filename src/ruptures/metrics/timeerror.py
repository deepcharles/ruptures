"""Mean time error."""

from ruptures.metrics._nearest import nearest_distances
from ruptures.metrics.sanity_check import sanity_check


def meantime(true_bkps, my_bkps):
    """For each computed changepoint, the mean time error is the average number
    of points to the closest true changepoint. Not a symetric funtion.

    A partition containing only `n_samples` has no changepoints. The error
    is 0.0 when both partitions have no changepoints and infinite when exactly
    one partition has no changepoints.

    Args:
        true_bkps (list): list of the last index of each regime (true
            partition).
        my_bkps (list): list of the last index of each regime (computed
            partition)

    Returns:
        float: mean time error.
    """
    sanity_check(true_bkps, my_bkps)
    # Partitions without breakpoints (e.g. [n_samples]) have an empty set of
    # changepoints: the error is 0 if both are empty and infinite if exactly
    # one of them is.
    if len(true_bkps) == 1 or len(my_bkps) == 1:
        return 0.0 if len(true_bkps) == len(my_bkps) else float("inf")
    return nearest_distances(my_bkps[:-1], true_bkps[:-1]).mean()
