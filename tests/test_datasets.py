from itertools import product

import pytest
import numpy as np

from ruptures.datasets import pw_constant, pw_linear, pw_normal, pw_wavy
from ruptures.utils import draw_bkps


def test_one_sample_per_segment():
    signal, bkps = pw_constant(n_samples=8, n_bkps=7, seed=2)
    assert bkps == list(range(1, 9))
    assert np.all(np.diff(signal[:, 0]) != 0)


def test_dense_partition():
    bkps = draw_bkps(n_samples=100, n_bkps=75, seed=0)
    assert len(bkps) == 76
    assert bkps[-1] == 100
    assert np.all(np.diff([0] + bkps) > 0)


@pytest.mark.parametrize("n_bkps", [-1, 5])
def test_impossible_partition(n_bkps):
    with pytest.raises(ValueError, match="n_bkps"):
        draw_bkps(n_samples=5, n_bkps=n_bkps)


@pytest.mark.parametrize("func", [pw_constant, pw_linear, pw_normal, pw_wavy])
def test_empty_arg(func):
    func()


@pytest.mark.parametrize(
    "func, n_samples, n_features, n_bkps, noise_std",
    product([pw_constant], range(20, 1000, 200), range(1, 4), [2, 5, 3], [None, 1, 2]),
)
def test_constant(func, n_samples, n_features, n_bkps, noise_std):
    signal, bkps = func(
        n_samples=n_samples, n_features=n_features, n_bkps=n_bkps, noise_std=noise_std
    )
    assert signal.shape == (n_samples, n_features)
    assert len(bkps) == n_bkps + 1
    assert bkps[-1] == n_samples


def test_seed(n_samples=200, n_features=3, n_bkps=5, noise_std=1, seed=12345):
    # pw_constant
    signal1, bkps1 = pw_constant(
        n_samples=n_samples,
        n_features=n_features,
        n_bkps=n_bkps,
        noise_std=noise_std,
        seed=seed,
    )
    signal2, bkps2 = pw_constant(
        n_samples=n_samples,
        n_features=n_features,
        n_bkps=n_bkps,
        noise_std=noise_std,
        seed=seed,
    )
    assert np.allclose(signal1, signal2)
    assert bkps1 == bkps2

    # pw_normal
    signal1, bkps1 = pw_normal(n_samples=n_samples, n_bkps=n_bkps, seed=seed)
    signal2, bkps2 = pw_normal(n_samples=n_samples, n_bkps=n_bkps, seed=seed)
    assert np.allclose(signal1, signal2)
    assert bkps1 == bkps2

    # pw_linear
    signal1, bkps1 = pw_linear(
        n_samples=n_samples,
        n_features=n_features,
        n_bkps=n_bkps,
        noise_std=noise_std,
        seed=seed,
    )
    signal2, bkps2 = pw_linear(
        n_samples=n_samples,
        n_features=n_features,
        n_bkps=n_bkps,
        noise_std=noise_std,
        seed=seed,
    )
    assert np.allclose(signal1, signal2)
    assert bkps1 == bkps2

    # pw_wavy
    signal1, bkps1 = pw_wavy(
        n_samples=n_samples, n_bkps=n_bkps, noise_std=noise_std, seed=seed
    )
    signal2, bkps2 = pw_wavy(
        n_samples=n_samples, n_bkps=n_bkps, noise_std=noise_std, seed=seed
    )
    assert np.allclose(signal1, signal2)
    assert bkps1 == bkps2


@pytest.mark.parametrize(
    "func, n_samples, n_features, n_bkps, noise_std",
    product([pw_linear], range(20, 1000, 200), range(1, 4), [2, 5, 3], [None, 1, 2]),
)
def test_linear(func, n_samples, n_features, n_bkps, noise_std):
    signal, bkps = func(
        n_samples=n_samples, n_features=n_features, n_bkps=n_bkps, noise_std=noise_std
    )
    assert signal.shape == (n_samples, n_features + 1)
    assert len(bkps) == n_bkps + 1
    assert bkps[-1] == n_samples


@pytest.mark.parametrize(
    "func, n_samples, n_bkps, noise_std",
    product([pw_wavy], range(20, 1000, 200), [2, 5, 3], [None, 1, 2]),
)
def test_wavy(func, n_samples, n_bkps, noise_std):
    signal, bkps = func(n_samples=n_samples, n_bkps=n_bkps, noise_std=noise_std)
    assert signal.shape == (n_samples,)
    assert len(bkps) == n_bkps + 1
    assert bkps[-1] == n_samples


@pytest.mark.parametrize(
    "func, n_samples, n_bkps", product([pw_normal], range(20, 1000, 200), [2, 5, 3])
)
def test_normal(func, n_samples, n_bkps):
    signal, bkps = func(n_samples=n_samples, n_bkps=n_bkps)
    assert signal.shape == (n_samples, 2)
    assert len(bkps) == n_bkps + 1
    assert bkps[-1] == n_samples
