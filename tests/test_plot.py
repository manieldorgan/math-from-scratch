import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from numerics.tools.plot import method_label, nonzero_abs, outside_legend

matplotlib.use("Agg")  # draw without opening a window


# ----- method_label() -----


def test_method_label_known_value():
    assert method_label("shifted_deflation") == "Shifted with deflation"


def test_method_label_fallback():
    assert method_label("some_new_method") == "Some new method"


def test_method_label_registered_names():
    assert method_label("rk4") == "Runge-Kutta 4"
    assert method_label("normal") == "Normal equations"


# ----- outside_legend() -----


def test_outside_legend_uses_first_panel():
    fig, axes = plt.subplots(1, 2, layout="constrained")
    axes[0].plot([0, 1], label="first")
    axes[0].plot([1, 0], label="second")
    legend = outside_legend(fig)
    assert [text.get_text() for text in legend.get_texts()] == [
        "first",
        "second",
    ]
    plt.close(fig)


def test_outside_legend_uses_chosen_panel():
    fig, axes = plt.subplots(1, 2, layout="constrained")
    axes[1].plot([0, 1], label="only here")
    legend = outside_legend(fig, axes[1])
    assert [text.get_text() for text in legend.get_texts()] == ["only here"]
    plt.close(fig)


def test_outside_legend_without_labels_raises():
    fig, ax = plt.subplots(layout="constrained")
    ax.plot([0, 1])
    with pytest.raises(ValueError, match="no labeled lines"):
        outside_legend(fig)
    plt.close(fig)


def test_outside_legend_without_panels_raises():
    fig = plt.figure(layout="constrained")
    with pytest.raises(ValueError, match="no panels"):
        outside_legend(fig)
    plt.close(fig)


# ----- nonzero_abs() -----
def test_nonzero_abs():
    result = nonzero_abs([-2.0, 0.0, 3.0])
    assert result[0] == 2.0
    assert np.isnan(result[1])
    assert result[2] == 3.0
