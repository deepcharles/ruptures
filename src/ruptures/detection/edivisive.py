r"""E-Divisive change point detection (Matteson & James, 2014)."""

from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist
from typing_extensions import Self

from ruptures.base import BaseEstimator
from ruptures.exceptions import BadSegmentationParameters


class EDivisive(BaseEstimator):
    r"""E-Divisive: energy-statistic-based change point detection.

    Detects multiple change points in multivariate time series by
    recursively splitting segments that maximise the empirical energy
    divergence.  No distributional assumption is required.

    At each iteration the algorithm selects the split point
    :math:`\tau^*` and segment :math:`[a, b)` that maximise the
    scaled energy statistic

    .. math::

        Q(\tau; a, b) = \frac{mn}{m+n}
        \left(
          \frac{2}{mn}\sum_{i=a}^{\tau-1}\sum_{j=\tau}^{b-1}
              \|\mathbf{x}_i - \mathbf{x}_j\|^\alpha
          - \frac{1}{m^2}\sum_{i,i'=a}^{\tau-1}
              \|\mathbf{x}_i - \mathbf{x}_{i'}\|^\alpha
          - \frac{1}{n^2}\sum_{j,j'=\tau}^{b-1}
              \|\mathbf{x}_j - \mathbf{x}_{j'}\|^\alpha
        \right),

    where :math:`m = \tau - a` and :math:`n = b - \tau`.

    A permutation test decides whether the best split is significant. It
    compares the maximum of :math:`Q` over all splits with the same maximum
    after permuting the observations within each segment.
    Alternatively, pass ``n_bkps`` to fix the number of breakpoints and
    skip significance testing.

    References:
        Matteson, D. S. & James, N. A. (2014). A Nonparametric Approach
        for Multiple Change Point Analysis of Multivariate Data.
        *Journal of the American Statistical Association*, 109(505), 334-345.

    Example:
        >>> import numpy as np
        >>> from ruptures import EDivisive
        >>> signal = np.concatenate([np.zeros(50), np.ones(50)])
        >>> EDivisive(n_perms=0).fit_predict(signal, n_bkps=1)
        [50, 100]
    """

    def __init__(
        self,
        alpha: float = 1.0,
        min_size: int = 2,
        n_perms: int = 200,
        sig_level: float = 0.05,
        seed: Optional[int] = None,
    ) -> None:
        """Initialise EDivisive.

        Args:
            alpha: exponent applied to pairwise Euclidean distances,
                must satisfy ``0 < alpha <= 2``. The default ``alpha=1``
                corresponds to standard Euclidean distances.
            min_size: minimum number of samples in any segment.
            n_perms: number of permutations used in the significance
                test.  Set to ``0`` to disable the test, in which case
                ``n_bkps`` is required.
            sig_level: significance level for the permutation test.
                Ignored when ``n_bkps`` is supplied to
                :meth:`predict`.
            seed: random seed of the permutations.
        """
        if not (0.0 < alpha <= 2.0):
            raise ValueError("alpha must satisfy 0 < alpha <= 2.")
        # The smallest possible p-value is 1 / (n_perms + 1)
        if n_perms > 0 and 1.0 / (n_perms + 1) > sig_level:
            raise ValueError("n_perms is too small to reach sig_level.")
        self.alpha = alpha
        self.min_size = min_size
        self.n_perms = n_perms
        self.sig_level = sig_level
        self.seed = seed

        self.signal: Optional[NDArray[np.floating]] = None
        self.n_samples: Optional[int] = None
        self._dist: Optional[NDArray[np.floating]] = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _q_stats(self, idx: NDArray[np.intp]) -> NDArray[np.floating]:
        """Return Q for every split of the observations ``idx``, in that order.

        Element ``m - 1`` separates the first ``m`` observations from the rest.
        """
        assert self._dist is not None  # guaranteed after fit()
        dist = self._dist[np.ix_(idx, idx)]
        size = idx.shape[0]
        m = np.arange(1, size)
        n = size - m
        # Sums of distances within the first m, from the first m to all, and overall.
        # The diagonal is zero, so each pair counts twice.
        within_a = 2.0 * np.cumsum(np.tril(dist).sum(axis=1))[:-1]
        to_all = np.cumsum(dist.sum(axis=1))
        cross = to_all[:-1] - within_a
        within_b = to_all[-1] - within_a - 2.0 * cross
        energy = 2.0 * cross / (m * n) - within_a / m**2 - within_b / n**2
        return energy * m * n / size

    def _best_q(self, idx: NDArray[np.intp]) -> tuple[Optional[int], float]:
        """Return the size of the first part of the best split, and its Q."""
        if idx.shape[0] < 2 * self.min_size:
            return None, -np.inf
        q = self._q_stats(idx)[self.min_size - 1 : idx.shape[0] - self.min_size]
        best = int(np.argmax(q))
        return best + self.min_size, float(q[best])

    def _best_split(self, start: int, end: int) -> tuple[Optional[int], float]:
        """Return ``(t*, Q*)`` — the optimal split and its Q value."""
        m, q = self._best_q(np.arange(start, end, dtype=np.intp))
        return (None if m is None else start + m), q

    def _perm_test(self, segments: list[tuple[int, int]], q_star: float) -> bool:
        """Return ``True`` if the best split of ``segments`` is significant.

        ``q_star`` is the maximum of Q over all splits of all segments,
        so it is compared with the same maximum after shuffling the
        observations within each segment, as in Section 3.2 of Matteson
        and James (2014).
        """
        exceed = 0
        for _ in range(self.n_perms):
            q_perm = max(
                self._best_q(self._rng.permutation(np.arange(start, end)))[1]
                for start, end in segments
            )
            exceed += q_perm >= q_star
        return (exceed + 1) / (self.n_perms + 1) <= self.sig_level

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, signal: NDArray[np.number]) -> Self:
        """Pre-compute the pairwise distance matrix.

        Args:
            signal: array of shape ``(n_samples,)`` or
                ``(n_samples, n_features)``.

        Returns:
            self
        """
        if signal.ndim == 1:
            self.signal = signal.reshape(-1, 1).astype(float)
        else:
            self.signal = signal.astype(float)
        self.n_samples = self.signal.shape[0]
        self._dist = cdist(self.signal, self.signal, metric="euclidean") ** self.alpha
        return self

    def predict(self, n_bkps: Optional[int] = None) -> list[int]:
        """Return the list of change points.

        Must be called after :meth:`fit`.

        Args:
            n_bkps: target number of change points.  When supplied,
                splitting stops as soon as ``n_bkps`` breakpoints have
                been found and no permutation test is performed.  When
                ``None``, the permutation test (controlled by
                ``n_perms`` and ``sig_level``) governs when to stop.

        Returns:
            Sorted list of breakpoint indices, by convention the last
            element equals ``n_samples``.

        Raises:
            BadSegmentationParameters: if ``fit`` was not called, if ``n_bkps``
                is negative, or if there is neither ``n_bkps`` nor a
                permutation test to stop the splitting.
        """
        if self.signal is None:
            raise BadSegmentationParameters("Call fit() before predict().")

        assert self.n_samples is not None

        if n_bkps is not None and n_bkps < 0:
            raise BadSegmentationParameters("n_bkps must be a non-negative integer.")

        if n_bkps is None and self.n_perms == 0:
            raise BadSegmentationParameters("Give n_bkps or set n_perms > 0.")

        self._rng = np.random.default_rng(self.seed)
        bkps: set[int] = set()
        # Best split of every segment that is long enough to be split.
        splits: dict[tuple[int, int], tuple[int, float]] = {}

        def add_segment(start: int, end: int) -> None:
            t, q = self._best_split(start, end)
            if t is not None:
                splits[start, end] = (t, q)

        add_segment(0, self.n_samples)
        while splits and (n_bkps is None or len(bkps) < n_bkps):
            segment = max(splits, key=lambda key: splits[key][1])
            t_best, q_best = splits[segment]
            if n_bkps is None and not self._perm_test(list(splits), q_best):
                break
            bkps.add(t_best)
            del splits[segment]
            add_segment(segment[0], t_best)
            add_segment(t_best, segment[1])

        bkps.add(self.n_samples)
        return sorted(bkps)

    def fit_predict(
        self,
        signal: NDArray[np.number],
        n_bkps: Optional[int] = None,
    ) -> list[int]:
        """Fit and predict in one step.

        Args:
            signal: array of shape ``(n_samples,)`` or
                ``(n_samples, n_features)``.
            n_bkps: see :meth:`predict`.

        Returns:
            see :meth:`predict`.
        """
        self.fit(signal)
        return self.predict(n_bkps=n_bkps)
