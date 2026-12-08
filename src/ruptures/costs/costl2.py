r"""CostL2 (least squared deviation)"""

from numpy.typing import NDArray
import numpy as np
from typing_extensions import Self


from ruptures.costs import NotEnoughPoints

from ruptures.base import BaseCost


class CostL2(BaseCost):
    r"""Least squared deviation."""

    model = "l2"

    def __init__(self) -> None:
        """Initialize the object."""
        self.signal = None
        self.min_size = 1
        self._cumsum = None
        self._cumsum_sq = None

    def fit(self, signal: NDArray[np.number]) -> Self:
        """Set parameters of the instance.

        Args:
            signal (array): array of shape (n_samples,) or (n_samples, n_features)

        Returns:
            self
        """
        if signal.ndim == 1:
            self.signal = signal.reshape(-1, 1)
        else:
            self.signal = signal

        # Cumulative sums give the cost of any segment in O(n_features)
        # instead of O(segment length). Centering is a shift, which leaves the
        # variance unchanged, but keeps the sums small and avoids the
        # catastrophic cancellation of the raw sum-of-squares formula.
        centered = self.signal - self.signal.mean(axis=0)
        zeros = np.zeros((1, centered.shape[1]))
        self._cumsum = np.concatenate([zeros, np.cumsum(centered, axis=0)])
        self._cumsum_sq = np.concatenate([zeros, np.cumsum(centered**2, axis=0)])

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

        n_samples = end - start
        sums = self._cumsum[end] - self._cumsum[start]
        sums_sq = self._cumsum_sq[end] - self._cumsum_sq[start]
        return float(np.sum(sums_sq - sums * sums / n_samples))

    def _segment_errors(self, starts, ends) -> NDArray[np.float64]:
        """Vectorized error() for broadcastable arrays of segment bounds."""
        starts = np.asarray(starts)
        ends = np.asarray(ends)
        n_samples = (ends - starts)[..., None]
        sums = self._cumsum[ends] - self._cumsum[starts]
        sums_sq = self._cumsum_sq[ends] - self._cumsum_sq[starts]
        return np.sum(sums_sq - sums * sums / n_samples, axis=-1)

    def error_scan(
        self, start: int, end: int, jump: int, min_size: int
    ) -> tuple[int | None, float]:
        """Return the best breakpoint of [start:end] and its gain.

        Same result as the generic scan, but all the candidates are evaluated
        at once from the cumulative sums.
        """
        if end - start < self.min_size:
            raise NotEnoughPoints
        candidates = np.arange(start, end, jump)
        candidates = candidates[
            (candidates - start >= min_size) & (end - candidates >= min_size)
        ]
        if candidates.size == 0:
            return None, 0
        gains = (
            self.error(start, end)
            - self._segment_errors(start, candidates)
            - self._segment_errors(candidates, end)
        )
        idx = int(np.argmax(gains))
        best = gains[idx]
        if np.isfinite(best):
            # Same tie-breaking as the generic scan: rightmost wins.
            idx = int(np.flatnonzero(gains == best)[-1])
        return int(candidates[idx]), float(gains[idx])
