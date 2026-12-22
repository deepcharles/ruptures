r"""Window-based change point detection."""

from typing import Any, Optional
from typing_extensions import Self
import numpy as np
from numpy.typing import NDArray
from scipy.signal import argrelmax

from ruptures.base import BaseCost, BaseEstimator
from ruptures.costs import cost_factory
from ruptures.utils import unzip, sanity_check
from ruptures.exceptions import BadSegmentationParameters


class Window(BaseEstimator):
    """Window sliding method."""

    def __init__(
        self,
        width: int = 100,
        model: str = "l2",
        custom_cost: Optional[BaseCost] = None,
        min_size: int = 2,
        jump: int = 5,
        params: Optional[dict[str, Any]] = None,
    ) -> None:
        """Instanciate with window length.

        Args:
            width (int, optional): window length. Defaults to 100 samples.
            model (str, optional): segment model, ["l1", "l2", "rbf"]. Not used if `custom_cost` is not None.
            custom_cost (BaseCost, optional): custom cost function. Defaults to None.
            min_size (int, optional): minimum segment length.
            jump (int, optional): subsample (one every *jump* points).
            params (dict, optional): a dictionary of parameters for the cost instance.`
        """
        self.min_size = min_size
        self.jump = jump
        self.width = 2 * (width // 2)
        self.n_samples = None
        self.signal = None
        self.inds = None
        if custom_cost is not None and isinstance(custom_cost, BaseCost):
            self.cost = custom_cost
        else:
            if params is None:
                self.cost = cost_factory(model=model)
            else:
                self.cost = cost_factory(model=model, **params)
        self.score = list()

    def _seg(
        self,
        n_bkps: Optional[int] = None,
        pen: Optional[float] = None,
        epsilon: Optional[float] = None,
    ) -> list[int]:
        """Sequential peak search.

        The stopping rule depends on the parameter passed to the function.

        Args:
            n_bkps (int): number of breakpoints to find before stopping.
            penalty (float): penalty value (>0)
            epsilon (float): reconstruction budget (>0)

        Returns:
            list: breakpoint index list
        """
        # initialization
        bkps = [self.n_samples]
        stop = False
        error = self.cost.sum_of_costs(bkps)
        # peak search
        # forcing order to be above one in case jump is too large (issue #16)
        order = max(max(self.width, 2 * self.min_size) // (2 * self.jump), 1)
        peak_inds_shifted = argrelmax(self.score, order=order, mode="wrap")[0]

        gains = np.take(self.score, peak_inds_shifted)
        peak_inds_arr = np.take(self.inds, peak_inds_shifted)
        # sort according to score value
        if peak_inds_shifted.size:
            _, peak_inds = unzip(sorted(zip(gains, peak_inds_arr)))
            peak_inds = list(peak_inds)
        else:
            peak_inds = list()
        # Fallback candidates, used once the strict peaks are exhausted
        # (e.g. plateaued scores have no strict peak): every remaining
        # index, sorted by score. Without this, predict() could silently
        # return fewer breakpoints than requested (issue #406).
        is_peak = np.zeros(self.score.shape, dtype=bool)
        is_peak[peak_inds_shifted] = True
        # Only positive scores: a constant signal (all-zero score)
        # intentionally returns no breakpoint. Under pen/epsilon the
        # fallback only applies when there is no strict peak at all,
        # preserving the existing stopping behaviour otherwise.
        constant_signal = bool(np.all(self.signal == self.signal[0]))
        if constant_signal or (n_bkps is None and peak_inds):
            fallback_shifted = np.empty(0, dtype=int)
        else:
            fallback_shifted = np.flatnonzero(
                ~is_peak & ((self.score > 0) | (n_bkps is not None))
            )
        fallback_gains = np.take(self.score, fallback_shifted)
        fallback_inds_arr = np.take(self.inds, fallback_shifted)
        if fallback_shifted.size:
            _, fallback_inds = unzip(sorted(zip(fallback_gains, fallback_inds_arr)))
            fallback_inds = list(fallback_inds)
        else:
            fallback_inds = list()

        while not stop:
            stop = True

            if peak_inds:
                # index with maximum score among strict peaks
                bkp = peak_inds.pop()
            elif fallback_inds:
                bkp = fallback_inds.pop()
                if any(abs(bkp - b) < self.min_size for b in bkps):
                    # too close to an existing breakpoint; try the
                    # next-best fallback candidate
                    stop = False
                    continue
            else:  # no candidate left
                break

            if n_bkps is not None:
                if len(bkps) - 1 < n_bkps:
                    stop = False
            elif pen is not None:
                gain = error - self.cost.sum_of_costs(sorted([bkp] + bkps))
                if gain > pen:
                    stop = False
            elif epsilon is not None:
                if error > epsilon:
                    stop = False

            if not stop:
                bkps.append(bkp)
                bkps.sort()
                error = self.cost.sum_of_costs(bkps)

        return bkps

    def fit(self, signal: NDArray[np.number]) -> Self:
        """Compute params to segment signal.

        Args:
            signal (array): signal to segment. Shape (n_samples, n_features) or (n_samples,).

        Returns:
            self
        """
        # update some params
        if signal.ndim == 1:
            self.signal = signal.reshape(-1, 1)
        else:
            self.signal = signal
        self.n_samples, _ = self.signal.shape
        # indexes
        self.inds = np.arange(self.n_samples, step=self.jump)
        # delete borders
        keep = (self.inds >= self.width // 2) & (
            self.inds < self.n_samples - self.width // 2
        )
        self.inds = self.inds[keep]
        self.cost.fit(signal)
        # compute score
        score = list()
        for k in self.inds:
            start, end = k - self.width // 2, k + self.width // 2
            gain = self.cost.error(start, end)
            if np.isinf(gain) and gain < 0:
                # segment is constant and no improvment possible on start .. end
                score.append(0)
                continue
            gain -= self.cost.error(start, k) + self.cost.error(k, end)
            score.append(gain)
        self.score = np.array(score)
        return self

    def predict(
        self,
        n_bkps: Optional[int] = None,
        pen: Optional[float] = None,
        epsilon: Optional[float] = None,
    ) -> list[int]:
        """Return the optimal breakpoints.

        Must be called after the fit method. The breakpoints are associated with the signal passed
        to [`fit()`][ruptures.detection.window.Window.fit].
        The stopping rule depends on the parameter passed to the function.

        Args:
            n_bkps (int): number of breakpoints to find before stopping.
            pen (float): penalty value (>0)
            epsilon (float): reconstruction budget (>0)

        Raises:
            AssertionError: if none of `n_bkps`, `pen`, `epsilon` is set.
            BadSegmentationParameters: in case of impossible segmentation
                configuration

        Returns:
            list: sorted list of breakpoints
        """
        # raise an exception in case of impossible segmentation configuration
        if not sanity_check(
            n_samples=self.cost.signal.shape[0],
            n_bkps=0 if n_bkps is None else n_bkps,
            jump=self.jump,
            min_size=self.min_size,
        ):
            raise BadSegmentationParameters

        msg = "Give a parameter."
        assert any(param is not None for param in (n_bkps, pen, epsilon)), msg

        bkps = self._seg(n_bkps=n_bkps, pen=pen, epsilon=epsilon)
        return bkps

    def fit_predict(
        self,
        signal: NDArray[np.number],
        n_bkps: Optional[int] = None,
        pen: Optional[float] = None,
        epsilon: Optional[float] = None,
    ) -> list[int]:
        """Helper method to call fit and predict once."""
        self.fit(signal)
        return self.predict(n_bkps=n_bkps, pen=pen, epsilon=epsilon)
