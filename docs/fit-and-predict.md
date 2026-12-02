# Fitting and prediction: estimator basics

`ruptures` has an object-oriented modelling approach (largely inspired by [scikit-learn](https://scikit-learn.org/stable/getting_started.html)): change point detection algorithms are broken down into two conceptual objects that inherits from base classes: `BaseEstimator` and
`BaseCost`.


## Initializing a new estimator

Each change point detection algorithm inherits from the base class `ruptures.base.BaseEstimator`.
When a class that inherits from the base estimator is created, the `.__init__()` method initializes
an estimator with the following arguments:

* `model`: "l1", "l2", "normal", "rbf", "linear", etc. Cost function to use to compute the approximation error.
* `cost`: a custom cost function to the detection algorithm. Should be a `BaseCost` instance.
* `jump`: reduce the set of possible change point indexes; predicted change points can only be a multiple of `jump`.
* `min_size`: minimum number of samples between two change points.

## Making a prediction

The main methods are `.fit()`, `.predict()`, `.fit_predict()`:

- `.fit()`: generally takes a signal as input and fit the algorithm to the data.
- `.predict()`: performs the change point detection. This method returns a list of indexes corresponding to the end of each regimes. By design, the last element of this list is the number of samples.
- ``.fit_predict()``: helper method which calls ``.fit()`` and ``.predict()`` successively.

## Choosing a penalty

Use `predict(pen=...)` when the number of changes is unknown and the estimator supports a penalty.
For example, [Pelt](user-guide/detection/pelt.md) balances the sum of the segment costs against a penalty for each additional change.
A larger penalty favors fewer changes. In the following signal, splitting at index 5 reduces the sum of squared errors by 10.

```python
import numpy as np
import ruptures as rpt

signal = np.repeat([0.0, 2.0], 5)
algo = rpt.Pelt(model="l2", jump=1).fit(signal)
algo.predict(pen=8)   # [5, 10]
algo.predict(pen=12)  # [10]
```

For [squared-error costs](user-guide/costs/costl2.md) with independent Gaussian noise of common standard deviation `sigma`, a starting point is `dim * sigma**2 * np.log(n)`.
Here `n` is the number of samples, `dim` is the number of features, and `sigma` describes the noise within a segment.
This BIC-style rule charges `np.log(n)` per additional mean parameter, scaled by the noise variance to match the cost units.
For instance, doubling all signal values multiplies every squared error by four, so multiply the penalty by four to keep the same segmentation.
When using a different cost, compare a range of penalties on representative signals and check which changes persist.
