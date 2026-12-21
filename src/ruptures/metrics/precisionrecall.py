r"""Precision and recall."""

from itertools import product

from ruptures.metrics.sanity_check import sanity_check


def precision_recall(true_bkps, my_bkps, margin=10):
    """Calculate the precision/recall of an estimated segmentation compared
    with the true segmentation.

    If neither segmentation has changepoints, precision and recall are both
    1. If only the true segmentation has changepoints, precision is 1 and
    recall is 0. If only the predicted segmentation has changepoints,
    precision is 0 and recall is 1.

    See: https://github.com/deepcharles/ruptures/issues/411

    Args:
        true_bkps (list): list of the last index of each regime (true
            partition).
        my_bkps (list): list of the last index of each regime (computed
            partition).
        margin (int, optional): allowed error (in points).

    Returns:
        tuple: (precision, recall)
    """
    sanity_check(true_bkps, my_bkps)
    assert margin > 0, "Margin of error must be positive (margin = {})".format(margin)

    n_true, n_pred = len(true_bkps) - 1, len(my_bkps) - 1
    if n_true == 0 and n_pred == 0:
        return 1, 1
    if n_true == 0 and n_pred > 0:
        return 0, 1
    if n_true > 0 and n_pred == 0:
        return 1, 0

    used = set()
    true_pos = set(
        true_b
        for true_b, my_b in product(true_bkps[:-1], my_bkps[:-1])
        if my_b - margin < true_b < my_b + margin
        and not (my_b in used or used.add(my_b))
    )

    tp_ = len(true_pos)
    precision = tp_ / (len(my_bkps) - 1)
    recall = tp_ / (len(true_bkps) - 1)
    return precision, recall
