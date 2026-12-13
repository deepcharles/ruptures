from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from ruptures.costs import CostAR
from ruptures.datasets import pw_constant
from ruptures.detection import Binseg, BottomUp, Dynp, Pelt, Window, KernelCPD
from ruptures.exceptions import BadSegmentationParameters


@pytest.fixture(scope="module")
def signal_bkps_5D_n10():
    signal, bkps = pw_constant(n_samples=10, n_features=5, noise_std=1)
    return signal, bkps


@pytest.fixture(scope="module")
def signal_bkps_5D():
    signal, bkps = pw_constant(n_features=5, noise_std=1)
    return signal, bkps


@pytest.fixture(scope="module")
def signal_bkps_1D():
    signal, bkps = pw_constant(noise_std=1)
    return signal.astype(np.float32), bkps


@pytest.fixture(scope="module")
def signal_bkps_5D_no_noise():
    signal, bkps = pw_constant(n_features=5, noise_std=0)
    return signal, bkps


@pytest.fixture(scope="module")
def signal_bkps_1D_no_noise():
    signal, bkps = pw_constant(noise_std=0)
    return signal, bkps


@pytest.fixture(scope="module")
def signal_bkps_1D_constant():
    signal, bkps = np.zeros(200), [200]
    return signal, bkps


@pytest.mark.parametrize("algo", [Binseg, BottomUp, Dynp, Pelt, Window])
def test_empty(signal_bkps_1D, algo):
    signal, _ = signal_bkps_1D
    algo().fit(signal).predict(1)
    algo().fit_predict(signal, 1)


@pytest.mark.parametrize(
    "algo, model",
    product(
        [Binseg, BottomUp, Window],
        ["l1", "l2", "ar", "normal", "rbf", "rank", "mahalanobis"],
    ),
)
def test_model_1D(signal_bkps_1D, algo, model):
    signal, _ = signal_bkps_1D
    algo(model=model).fit_predict(signal, pen=1)
    ret = algo(model=model).fit_predict(signal, n_bkps=1)
    assert len(ret) == 2
    assert ret[-1] == signal.shape[0]
    algo(model=model).fit_predict(signal, epsilon=10)


@pytest.mark.parametrize(
    "algo, model",
    product([Dynp, Pelt], ["l1", "l2", "ar", "normal", "rbf", "rank", "mahalanobis"]),
)
def test_model_1D_bis(signal_bkps_1D, algo, model):
    signal, _ = signal_bkps_1D
    algo_t = algo(model=model)
    ret = algo_t.fit_predict(signal, 1)
    if isinstance(algo_t, Dynp):
        assert len(ret) == 2
    assert ret[-1] == signal.shape[0]


@pytest.mark.parametrize(
    "algo, model",
    product(
        [Dynp, Binseg, BottomUp, Window, Pelt],
        ["l1", "l2", "ar", "normal", "rbf", "rank"],
    ),
)
def test_model_1D_constant(signal_bkps_1D_constant, algo, model):
    signal, _ = signal_bkps_1D_constant
    algo = algo(model=model)
    if isinstance(algo, Dynp) or isinstance(algo, BottomUp) or isinstance(algo, Binseg):
        ret = algo.fit_predict(signal=signal, n_bkps=1)
        # Even with constant signals, return the specified number of
        # change-points.
        assert len(ret) == 2
    if isinstance(algo, Window):
        ret = algo.fit_predict(signal=signal, n_bkps=1)
        # With constant signal, this search method returns 0 change-point.
        assert len(ret) == 1
    if isinstance(algo, Pelt):
        ret = algo.fit_predict(signal=signal, pen=1)
        # With constant signal, this search method returns 0 change-point.
        assert len(ret) == 1
    assert ret[-1] == signal.shape[0], "The last change-point is equal to"
    " n_samples."


@pytest.mark.parametrize("algo", [Binseg, Window])
def test_costnormal_on_constant_old_behaviour(signal_bkps_1D_constant, algo):
    signal, _ = signal_bkps_1D_constant
    algo = algo(model="normal", params={"add_small_diag": False})
    ret = algo.fit_predict(signal=signal, n_bkps=2)
    # With constant signal, this search method returns 0 change-point.
    assert len(ret) == 1
    # The last change-point is equal to n_samples.
    assert ret[-1] == signal.shape[0], "The last change-point is equal to"
    " n_samples."


@pytest.mark.parametrize(
    "algo, model",
    product(
        [Binseg, BottomUp, Window],
        ["l1", "l2", "linear", "normal", "rbf", "rank", "mahalanobis"],
    ),
)
def test_model_5D(signal_bkps_5D, algo, model):
    signal, _ = signal_bkps_5D
    algo(model=model).fit_predict(signal, pen=1)
    ret = algo(model=model).fit_predict(signal, n_bkps=1)
    assert len(ret) == 2
    algo(model=model).fit_predict(signal, epsilon=10)


@pytest.mark.parametrize(
    "algo, model",
    product(
        [Dynp, Pelt],
        ["l1", "l2", "linear", "normal", "rbf", "rank", "mahalanobis"],
    ),
)
def test_model_5D_bis(signal_bkps_5D, algo, model):
    signal, _ = signal_bkps_5D
    algo_t = algo(model=model)
    ret = algo_t.fit_predict(signal, 1)
    if isinstance(algo_t, Dynp):
        assert len(ret) == 2


@pytest.mark.parametrize("algo", [Binseg, BottomUp, Window, Dynp, Pelt])
def test_custom_cost(signal_bkps_1D, algo):
    signal, _ = signal_bkps_1D
    c = CostAR(order=10)
    algo_t = algo(custom_cost=c)
    ret = algo_t.fit_predict(signal, 1)
    if isinstance(algo_t, Pelt):
        assert len(ret) >= 2
    else:
        assert len(ret) == 2


@pytest.mark.parametrize("algo", [Binseg, BottomUp, Window, Dynp, Pelt])
def test_pass_param_to_cost(signal_bkps_1D, algo):
    signal, _ = signal_bkps_1D
    algo_t = algo(model="ar", params={"order": 10})
    ret = algo_t.fit_predict(signal, 1)
    if isinstance(algo_t, Pelt):
        assert len(ret) >= 2
    else:
        assert len(ret) == 2


@pytest.mark.parametrize(
    "kernel, min_size",
    product(["linear"], [2, 5]),
)
def test_kernelcpd_1D_linear(signal_bkps_1D, kernel, min_size):
    signal, bkps = signal_bkps_1D
    ret = (
        KernelCPD(kernel=kernel, min_size=min_size, jump=1)
        .fit(signal)
        .predict(n_bkps=len(bkps) - 1)
    )
    assert len(ret) == len(bkps)


@pytest.mark.parametrize(
    "kernel, min_size",
    product(["linear"], [2, 5]),
)
def test_kernelcpd_5D_linear(signal_bkps_5D, kernel, min_size):
    signal, bkps = signal_bkps_5D
    ret = (
        KernelCPD(kernel=kernel, min_size=min_size, jump=1)
        .fit(signal)
        .predict(n_bkps=len(bkps) - 1)
    )
    assert len(ret) == len(bkps)


@pytest.mark.parametrize(
    "kernel, min_size",
    product(["rbf"], [2, 5]),
)
def test_kernelcpd_1D_rbf(signal_bkps_1D, kernel, min_size):
    signal, bkps = signal_bkps_1D
    ret = (
        KernelCPD(kernel=kernel, min_size=min_size, jump=1, params={"gamma": 1.5})
        .fit(signal)
        .predict(n_bkps=len(bkps) - 1)
    )
    assert len(ret) == len(bkps)


@pytest.mark.parametrize(
    "kernel, min_size",
    product(["rbf"], [2, 5]),
)
def test_kernelcpd_5D_rbf(signal_bkps_5D, kernel, min_size):
    signal, bkps = signal_bkps_5D
    ret = (
        KernelCPD(kernel=kernel, min_size=min_size, jump=1, params={"gamma": 1.5})
        .fit(signal)
        .predict(n_bkps=len(bkps) - 1)
    )
    assert len(ret) == len(bkps)


@pytest.mark.parametrize(
    "kernel, min_size",
    product(["linear"], [2, 5]),
)
def test_kernelcpd_1D_no_noise_linear(signal_bkps_1D_no_noise, kernel, min_size):
    signal, bkps = signal_bkps_1D_no_noise
    res = (
        KernelCPD(kernel=kernel, min_size=min_size, jump=1)
        .fit(signal)
        .predict(n_bkps=len(bkps) - 1)
    )
    assert res == bkps


@pytest.mark.parametrize(
    "kernel, min_size",
    product(["linear"], [2, 5]),
)
def test_kernelcpd_5D_no_noise_linear(signal_bkps_5D_no_noise, kernel, min_size):
    signal, bkps = signal_bkps_5D_no_noise
    res = (
        KernelCPD(kernel=kernel, min_size=min_size, jump=1)
        .fit(signal)
        .predict(n_bkps=len(bkps) - 1)
    )
    assert res == bkps


@pytest.mark.parametrize(
    "kernel, min_size",
    product(["rbf"], [2, 5]),
)
def test_kernelcpd_1D_no_noise_rbf(signal_bkps_1D_no_noise, kernel, min_size):
    signal, bkps = signal_bkps_1D_no_noise
    res = (
        KernelCPD(kernel=kernel, min_size=min_size, jump=1, params={"gamma": 1.5})
        .fit(signal)
        .predict(n_bkps=len(bkps) - 1)
    )
    assert res == bkps


@pytest.mark.parametrize(
    "kernel, min_size",
    product(["rbf"], [2, 5]),
)
def test_kernelcpd_5D_no_noise_rbf(signal_bkps_5D_no_noise, kernel, min_size):
    signal, bkps = signal_bkps_5D_no_noise
    res = (
        KernelCPD(kernel=kernel, min_size=min_size, jump=1, params={"gamma": 1.5})
        .fit(signal)
        .predict(n_bkps=len(bkps) - 1)
    )
    assert res == bkps


# Exhaustive test of KernelCPD
@pytest.mark.parametrize("kernel", ["linear", "rbf", "cosine"])
def test_kernelcpd(signal_bkps_5D, kernel):
    signal, bkps = signal_bkps_5D
    # Test we do not compute if intermediary results exist
    algo_temp = KernelCPD(kernel=kernel)
    algo_temp.fit(signal).predict(n_bkps=len(bkps) - 1)
    algo_temp.predict(n_bkps=1)
    # Test penalized version
    KernelCPD(kernel=kernel).fit(signal).predict(pen=0.2)
    # Test fit_predict
    KernelCPD(kernel=kernel).fit_predict(signal, pen=0.2)


@pytest.mark.parametrize("kernel", ["linear", "rbf", "cosine"])
def test_kernelcpd_small_signal(signal_bkps_5D_n10, kernel):
    signal, _ = signal_bkps_5D_n10
    algo_temp = KernelCPD(kernel=kernel)
    with pytest.raises(BadSegmentationParameters):
        KernelCPD(kernel=kernel, min_size=10, jump=2).fit_predict(signal, n_bkps=2)
    with pytest.raises(AssertionError):
        KernelCPD(kernel=kernel, min_size=10, jump=2).fit_predict(signal, n_bkps=0)
    with pytest.raises(BadSegmentationParameters):
        KernelCPD(kernel=kernel, min_size=10, jump=2).fit_predict(signal, pen=0.2)
    assert (
        len(KernelCPD(kernel=kernel, min_size=5, jump=2).fit_predict(signal, pen=0.2))
        > 0
    )


@pytest.mark.parametrize("kernel", ["linear", "rbf", "cosine"])
def test_kernelcpd_small_signal_same_result(signal_bkps_5D_n10, kernel):
    signal, _ = signal_bkps_5D_n10
    algo = KernelCPD(kernel=kernel)
    list_of_segmentations = list()
    n_iter = 100
    for _ in range(n_iter):
        bkps = algo.fit(signal=signal).predict(pen=1.0)
        list_of_segmentations.append(bkps)

    # test if all segmentations are equal
    first_bkps = list_of_segmentations[0]
    all_elements_are_equal = all(
        first_bkps == other_bkps for other_bkps in list_of_segmentations[1:]
    )
    err_msg = "KernelCPD returns different segmentations on the same signal."
    assert all_elements_are_equal, err_msg


@pytest.mark.parametrize(
    "algo, model",
    product(
        [Binseg, BottomUp, Window],
        ["l1", "l2", "ar", "normal", "rbf", "rank", "mahalanobis"],
    ),
)
def test_model_small_signal(signal_bkps_5D_n10, algo, model):
    signal, _ = signal_bkps_5D_n10
    with pytest.raises(BadSegmentationParameters):
        algo(model=model, min_size=5, jump=2).fit_predict(signal, n_bkps=2)
    assert len(algo(model=model, min_size=5, jump=2).fit_predict(signal, pen=10**6)) > 0
    assert (
        len(algo(model=model, min_size=5, jump=2).fit_predict(signal, epsilon=10)) > 0
    )
    assert len(algo(model=model, min_size=9, jump=2).fit_predict(signal, pen=10**6)) > 0


@pytest.mark.parametrize(
    "model",
    ["l1", "l2", "ar", "normal", "rbf", "rank", "mahalanobis"],
)
def test_binseg_min_size(signal_bkps_5D_n10, model):
    signal, _ = signal_bkps_5D_n10

    c_bkps = Binseg(model=model, min_size=5, jump=1).fit_predict(signal, n_bkps=1)
    assert all([a == b for a, b in zip(c_bkps, [5, 10])])


@pytest.mark.parametrize(
    "model", ["l1", "l2", "ar", "normal", "rbf", "rank", "mahalanobis"]
)
def test_model_small_signal_dynp(signal_bkps_5D_n10, model):
    signal, _ = signal_bkps_5D_n10
    with pytest.raises(BadSegmentationParameters):
        Dynp(model=model, min_size=5, jump=2).fit_predict(signal, 2)
    with pytest.raises(BadSegmentationParameters):
        Dynp(model=model, min_size=9, jump=2).fit_predict(signal, 2)
    with pytest.raises(BadSegmentationParameters):
        Dynp(model=model, min_size=11, jump=2).fit_predict(signal, 2)
    # Test if it can find the single eligible break point compatible with min_size
    c_bkps = Dynp(model=model, min_size=5, jump=1).fit_predict(signal, 1)
    assert all([a == b for a, b in zip(c_bkps, [5, 10])])


@pytest.mark.parametrize(
    "model", ["l1", "l2", "ar", "normal", "rbf", "rank", "mahalanobis"]
)
def test_model_small_signal_pelt(signal_bkps_5D_n10, model):
    signal, _ = signal_bkps_5D_n10
    with pytest.raises(BadSegmentationParameters):
        Pelt(model=model, min_size=11, jump=2).fit_predict(signal, 2)
    assert len(Pelt(model=model, min_size=10, jump=2).fit_predict(signal, 1.0)) > 0


def test_binseg_deepcopy():
    binseg = Binseg()
    binseg_copy = deepcopy(binseg)
    assert id(binseg.single_bkp) != id(binseg_copy.single_bkp)


def test_min_size_kernelcpd(signal_bkps_1D):
    """Make sure that KernelCPD can handled min_size=1.

    see https://github.com/deepcharles/ruptures/issues/269
    """
    signal, _ = signal_bkps_1D
    # test if the attribute min_size is set to 1
    algo = KernelCPD(kernel="rbf", min_size=1).fit(signal=signal)
    assert algo.min_size == 1

    # test if it can predict segments of size 1
    n_samples = signal.shape[0]
    algo.predict(n_bkps=n_samples - 1)


def test_window_plateau_score():
    """Plateaued scores have no strict peak; predict must not silently return
    fewer breakpoints than requested.

    see https://github.com/deepcharles/ruptures/issues/406
    """
    signal = np.array([3.0, 1, 0, 0, 3, 0, 3, 1])
    algo = Window(width=2, model="l2", min_size=1, jump=1).fit(signal)
    bkps = algo.predict(n_bkps=1)
    assert len(bkps) == 2
    assert bkps[-1] == len(signal)
    # pen/epsilon modes must not return early either: the best
    # single-breakpoint gain is > 0.01
    assert len(algo.predict(pen=0.01)) >= 2
    assert len(algo.predict(epsilon=0.01)) >= 2


def test_window_n_bkps_exhaustive_small():
    """Every small integer signal returns exactly n_bkps breakpoints."""
    for values in product([0.0, 1.0, 2.0], repeat=6):
        signal = np.array(values)
        algo = Window(width=2, model="l2", min_size=1, jump=1).fit(signal)
        if len(set(values)) == 1:
            continue  # constant signal: 0 breakpoint by design
        assert len(algo.predict(n_bkps=1)) == 2
