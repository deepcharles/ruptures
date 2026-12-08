r"""All estimators and cost functions are subclasses of.

[`BaseEstimator`][ruptures.base.BaseEstimator] and
[`BaseCost`][ruptures.base.BaseCost] respectively.
"""

import abc
from typing_extensions import Self
import numpy as np
from ruptures.utils import pairwise


class BaseEstimator(metaclass=abc.ABCMeta):
    """Base class for all change point detection estimators.

    Notes:
        All estimators should specify all the parameters that can be set
        at the class level in their ``__init__`` as explicit keyword
        arguments (no ``*args`` or ``**kwargs``).
    """

    @abc.abstractmethod
    def fit(self, *args, **kwargs) -> Self:
        """To call the segmentation algorithm."""
        pass

    @abc.abstractmethod
    def predict(self, *args, **kwargs) -> list[int]:
        """To call the segmentation algorithm."""
        pass

    @abc.abstractmethod
    def fit_predict(self, *args, **kwargs) -> list[int]:
        """To call the segmentation algorithm."""
        pass


class BaseCost(object, metaclass=abc.ABCMeta):
    """Base class for all segment cost classes.

    Notes:
        All classes should specify all the parameters that can be set
        at the class level in their ``__init__`` as explicit keyword
        arguments (no ``*args`` or ``**kwargs``).
    """

    @abc.abstractmethod
    def fit(self, *args, **kwargs) -> Self:
        """Set the parameters of the cost function, for instance the Gram
        matrix, etc."""
        pass

    @abc.abstractmethod
    def error(self, start: int, end: int) -> float:
        """Returns the cost on segment [start:end]."""
        pass

    def error_scan(
        self, start: int, end: int, jump: int, min_size: int
    ) -> tuple[int | None, float]:
        """Return the best breakpoint of [start:end] and its gain.

        The default implementation evaluates every candidate one by one.
        Costs with a cheaper formulation can override this method.

        Args:
            start (int): start of the segment
            end (int): end of the segment
            jump (int): subsample (one every *jump* points)
            min_size (int): minimum segment length

        Returns:
            tuple: (best breakpoint or None, gain)
        """
        segment_cost = self.error(start, end)
        if np.isinf(segment_cost) and segment_cost < 0:  # if cost is -inf
            return None, 0
        best_bkp, best_gain = None, 0
        for bkp in range(start, end, jump):
            if bkp - start >= min_size and end - bkp >= min_size:
                gain = (
                    segment_cost
                    - self.error(start, bkp)
                    - self.error(bkp, end)
                )
                # Same tie-breaking as max((gain, bkp)...): on equal gains the
                # rightmost breakpoint wins.
                if best_bkp is None or gain >= best_gain:
                    best_bkp, best_gain = bkp, gain
        return best_bkp, best_gain

    def sum_of_costs(self, bkps: list[int]) -> float:
        """Returns the sum of segments cost for the given segmentation.

        Args:
            bkps (list): list of change points. By convention, bkps[-1]==n_samples.

        Returns:
            float: sum of costs
        """
        soc = sum(self.error(start, end) for start, end in pairwise([0] + bkps))
        return soc

    @property
    @abc.abstractmethod
    def model(self) -> str:
        pass
