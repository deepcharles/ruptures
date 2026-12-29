import numpy as np
import pytest

from ruptures.metrics import (
    hamming,
    hausdorff,
    meantime,
    precision_recall,
    randindex,
)
from ruptures.metrics.sanity_check import BadPartitions


@pytest.fixture(scope="module")
def b_mb():
    return [100, 200, 350, 400, 500], [101, 201, 301, 401, 500]


def test_hausdorff(b_mb):
    b, mb = b_mb
    m = hausdorff(b, mb)
    assert m > 0
    m = hausdorff(b, b)
    assert m == 0


@pytest.mark.parametrize("offset", [0, 2**53])
def test_hausdorff_uneven_changepoints(offset):
    # The largest nearest-neighbor distance is in the interior of the
    # denser partition. Translating both partitions must preserve it.
    left = [offset + i for i in (2, 12, 20)]
    right = [offset + i for i in (1, 3, 7, 13, 20)]
    assert hausdorff(left, right) == 5.0
    assert hausdorff(right, left) == 5.0


@pytest.mark.parametrize("dtype, point", [(np.float16, 2050), (np.float32, 2**24 + 2)])
def test_distances_promote_low_precision_floats(dtype, point):
    left = np.array([1, point + 2], dtype=dtype)
    right = np.array([point, point + 2], dtype=dtype)
    assert hausdorff(left, right) == point - 1
    assert meantime(left, right) == point - 1


def test_meantime_matches_each_prediction_to_nearest_truth():
    start = 2**53
    truth = np.array([start + 12, start + 2, start + 20], dtype=np.uint64)
    predicted = np.array([start + i for i in (1, 3, 7, 13, 20)], dtype=np.uint64)
    assert meantime(truth, predicted) == 2.0
    assert meantime(predicted, truth) == 1.0


def test_randindex(b_mb):
    b, mb = b_mb
    m = randindex(b, mb)
    assert 1 > m > 0
    m = randindex(b, b)
    assert m == 1


def test_meantime(b_mb):
    b, mb = b_mb
    m = meantime(b, mb)
    assert m > 0
    m = meantime(b, b)
    assert m == 0


@pytest.mark.parametrize("margin", range(1, 20, 2))
def test_precision_recall(b_mb, margin):
    b, mb = b_mb
    p, r = precision_recall(b, mb, margin=margin)
    assert 0 <= p < 1
    assert 0 <= r < 1
    p, r = precision_recall(b, b, margin=margin)
    assert (p, r) == (1, 1)
    p, r = precision_recall(b, [b[-1]], margin=margin)


@pytest.mark.parametrize(
    "metric", [hamming, hausdorff, meantime, precision_recall, randindex]
)
def test_exception(b_mb, metric):
    true_bkps, my_bkps = b_mb
    with pytest.raises(BadPartitions):
        m = metric(true_bkps, [])
    with pytest.raises(BadPartitions):
        m = metric([], my_bkps)
    with pytest.raises(BadPartitions):
        m = metric([10, 10, 500], [10, 500])
    with pytest.raises(BadPartitions):
        m = metric([10, 500], [10, 501])


def test_metrics_no_breakpoints():
    # Identical partitions without breakpoints.
    assert hausdorff([500], [500]) == 0
    assert meantime([500], [500]) == 0
    assert precision_recall([500], [500]) == (1, 1)
    # Exactly one partition without breakpoints.
    assert hausdorff([500], [250, 500]) == float("inf")
    assert hausdorff([250, 500], [500]) == float("inf")
    assert meantime([500], [250, 500]) == float("inf")
    assert meantime([250, 500], [500]) == float("inf")
    # No true changepoints: every prediction is wrong,
    # nothing is missed.
    assert precision_recall([500], [250, 500]) == (0, 1)
    # No predicted changepoints: no prediction is wrong,
    # everything is missed.
    assert precision_recall([250, 500], [500]) == (1, 0)
