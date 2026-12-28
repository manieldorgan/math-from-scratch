import numpy as np
import pytest

from numerics.tools.stats import measured_rate, representative_index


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
