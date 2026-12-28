import numpy as np
import pytest

from numerics.tools.stats import (
    fitted_slope,
    measured_rate,
    median_of_successes,
    representative_index,
    summarize,
)


# In every column the ranks are 0, 1, 2 and the median rank is 1, so the
# middle case is at distance 0 and the others at distance 2
def test_representative_index_known_value():
    assert representative_index([[1, 10], [2, 20], [3, 30]]) == 1


# The middle case would tie for the best distance, but it has a failure
def test_representative_index_skips_failures():
    assert representative_index([[1, 1], [2, np.inf], [3, 3]]) == 2


def test_representative_index_single_case():
    assert representative_index([[5.0, 7.0]]) == 0


@pytest.mark.parametrize(
    "scores, message",
    [
        ([1.0, 2.0], "2-D"),
        (np.empty((0, 2)), "2-D"),
        ([[1.0, np.nan]], "NaN"),
        ([[np.inf, 1.0], [2.0, np.inf]], "Every case"),
    ],
    ids=["1d", "empty", "nan", "all-failed"],
)
def test_representative_index_invalid_input_raises(scores, message):
    with pytest.raises(ValueError, match=message):
        representative_index(scores)


# A sequence that halves at every step has a rate of 1/2
def test_measured_rate_known_value():
    assert measured_rate([1.0, 0.5, 0.25, 0.125], 0, 3) == pytest.approx(0.5)


def test_measured_rate_uses_only_the_two_positions():
    assert measured_rate([4.0, 100.0, 1.0], 0, 2) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "values, start, stop, message",
    [
        ([[1.0, 2.0]], 0, 1, "1-D"),
        ([1.0, 2.0], 1, 1, "start and stop"),
        ([1.0, 2.0], 0, 2, "start and stop"),
        ([1.0, 2.0], -1, 1, "start and stop"),
        ([0.0, 2.0], 0, 1, "positive"),
        ([1.0, np.nan], 0, 1, "positive"),
    ],
    ids=["2d", "equal", "stop-too-large", "start-negative", "zero", "nan"],
)
def test_measured_rate_invalid_input_raises(values, start, stop, message):
    with pytest.raises(ValueError, match=message):
        measured_rate(values, start, stop)


# ----- fitted_slope() -----


# The data y = 3 x^2 lie on a line of slope 2 on logarithmic axes
def test_fitted_slope_known_value():
    x = np.array([1.0, 10.0, 100.0, 1000.0])
    assert fitted_slope(x, 3 * x**2) == pytest.approx(2.0)


def test_fitted_slope_mask_leaves_out_points():
    x = np.array([1.0, 10.0, 100.0, 1000.0])
    y = np.array([1.0, 10.0, 100.0, 5.0])
    assert fitted_slope(x, y, mask=[True, True, True, False]) == pytest.approx(
        1.0
    )


# Entries outside the mask may be anything, including NaN and zero
def test_fitted_slope_ignores_bad_values_outside_mask():
    x = np.array([1.0, 10.0, 100.0, 1000.0])
    y = np.array([np.nan, 10.0, 100.0, 0.0])
    assert fitted_slope(
        x, y, mask=[False, True, True, False]
    ) == pytest.approx(1.0)


def test_fitted_slope_too_few_points_is_nan():
    assert np.isnan(fitted_slope([1.0, 10.0], [1.0, 10.0], mask=[True, False]))


@pytest.mark.parametrize(
    "x, y, mask, message",
    [
        ([1.0, 2.0], [1.0], None, "same length"),
        ([[1.0, 2.0]], [[1.0, 2.0]], None, "same length"),
        ([1.0, 2.0], [1.0, 2.0], [True], "mask"),
        ([1.0, 2.0], [1.0, 0.0], None, "positive"),
        ([1.0, -2.0], [1.0, 2.0], None, "positive"),
        ([1.0, 2.0], [1.0, np.inf], None, "positive"),
    ],
    ids=["lengths", "2d", "mask-shape", "zero", "negative", "infinite"],
)
def test_fitted_slope_invalid_input_raises(x, y, mask, message):
    with pytest.raises(ValueError, match=message):
        fitted_slope(x, y, mask)


# ----- summarize -----


# The runs 1, 2, 3 have mean 2 and sample standard deviation 1
def test_summarize_known_value():
    means, ses = summarize([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]])
    assert means == pytest.approx(np.array([2.0, 5.0]))
    assert ses == pytest.approx(np.array([1 / np.sqrt(3), 0.0]))


def test_summarize_too_few_runs_raises():
    with pytest.raises(ValueError, match="two runs"):
        summarize([[1.0], [2.0]])


# ----- median_of_successes -----


def test_median_of_successes():
    values = [[1.0, np.nan, 3.0], [np.nan, np.nan, np.nan], [4.0, 5.0, 6.0]]
    result = median_of_successes(values)
    assert result[0] == 2.0
    assert np.isnan(result[1])
    assert result[2] == 5.0


def test_median_of_successes_scalar_raises():
    with pytest.raises(ValueError, match="one axis"):
        median_of_successes(1.0)
