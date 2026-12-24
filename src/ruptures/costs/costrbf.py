r"""Kernelized mean change."""

from typing import Optional
from typing_extensions import Self
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import pdist, squareform

from ruptures.exceptions import NotEnoughPoints
from ruptures.base import BaseCost


class CostRbf(BaseCost):
    r"""Kernel cost function (rbf kernel)."""

    model = "rbf"

    def __init__(self, gamma: Optional[float] = None) -> None:
        """Initialize the object."""
        self.min_size = 1
        self.gamma = gamma
        self.has_custom_gamma = False if gamma is None else True
        self._gram = None

    @property
    def gram(self) -> NDArray[np.number]:
        """Generate the gram matrix (lazy loading).

        Only access this function after a `.fit()` (otherwise
        `self.signal` is not defined).
        """
        if self._gram is None:
            K = pdist(self.signal, metric="sqeuclidean")
            if self.gamma is None:
                self.gamma = 1.0
                # median heuristics
                K_median = np.median(K)
                if K_median != 0:
                    # K /= K_median
                    self.gamma = 1 / K_median
            K *= self.gamma
            # Clip only above, to avoid exponential underflow for distant
            # pairs. A lower clip would change near-identical pairs from
            # k ~= 1 to k = exp(-1e-2), giving a constant segment a
            # nonzero cost (see #407).
            np.clip(K, None, 1e2, K)
            self._gram = np.exp(squareform(-K))
        return self._gram

    def fit(self, signal: NDArray[np.number]) -> Self:
        """Sets parameters of the instance.

        Args:
            signal (array): signal. Shape (n_samples,) or (n_samples, n_features)

        Returns:
            self
        """
        if signal.ndim == 1:
            self.signal = signal.reshape(-1, 1)
        else:
            self.signal = signal

        # The gram matrix and the median-heuristic gamma depend on the signal;
        # discard values computed for a previously fitted signal.
        self._gram = None
        if self.has_custom_gamma is False:
            self.gamma = None

        # If gamma is none, set it using the median heuristic.
        # This heuristic involves computing the gram matrix which is lazy loaded
        # so we simply access the `.gram` property
        if self.gamma is None:
            self.gram

        return self

    def error(self, start: int, end: int) -> float:
        """Return the approximation cost on the segment [start:end].

        Args:
            start (int): start of the segment
            end (int): end of the segment

        Returns:
            segment cost

        Raises:
            NotEnoughPoints: when the segment is too short (less than `min_size` samples).
        """
        if end - start < self.min_size:
            raise NotEnoughPoints
        sub_gram = self.gram[start:end, start:end]
        val = np.diagonal(sub_gram).sum()
        val -= sub_gram.sum() / (end - start)
        return val
