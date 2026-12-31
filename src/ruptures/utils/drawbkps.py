r"""Draw a random partition."""

from typing import Optional
import numpy as np


def draw_bkps(
    n_samples: int = 100, n_bkps: int = 3, seed: Optional[int] = None
) -> list[int]:
    """Draw a random partition into nonempty segments.

    Raises:
        ValueError: if the number of changes is negative or at least
            the number of samples.
    """
    if not 0 <= n_bkps < n_samples:
        raise ValueError("n_bkps must satisfy 0 <= n_bkps < n_samples")

    rng = np.random.default_rng(seed=seed)
    alpha = np.ones(n_bkps + 1) / (n_bkps + 1) * 2000
    bkps = np.cumsum(rng.dirichlet(alpha) * n_samples).astype(int).tolist()

    # Rounding can leave empty segments. Keep each change after the previous
    # one and reserve at least one sample for each remaining segment.
    previous = 0
    for i in range(n_bkps):
        latest = n_samples - (n_bkps - i)
        bkps[i] = min(max(bkps[i], previous + 1), latest)
        previous = bkps[i]
    bkps[-1] = n_samples
    return bkps
