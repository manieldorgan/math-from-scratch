"""General plotting helper functions."""

import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend

# Display name for every method name whose default form reads badly
_LABELS = {
    "unshifted": "Unshifted",
    "shifted": "Shifted",
    "shifted_deflation": "Shifted with deflation",
    "forward_euler": "Forward Euler",
    "heun": "Heun",
    "rk4": "Runge-Kutta 4",
    "backward_euler": "Backward Euler",
    "crank_nicolson": "Crank-Nicolson",
    "normal": "Normal equations",
    "qr": "QR (Gram-Schmidt)",
    "numpy": "NumPy (Householder QR)",
}


def method_label(method: str) -> str:
    """Return the display name of a method, for tables and plot labels.

    Parameters
    ----------
    method : str
        A method name as used in code, such as "shifted_deflation".

    Returns
    -------
    str
        The display name. A name that isn't registered is returned with its
        underscores replaced by spaces and its first letter capitalized.
    """
    method = str(method)
    if method in _LABELS:
        return _LABELS[method]
    return method.replace("_", " ").capitalize()


def outside_legend(fig: Figure, ax: Axes | None = None) -> Legend:
    """Add one legend to the right of a figure, outside its panels.

    The figure must have been created with `layout="constrained"`, which
    makes room for the legend.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes, optional
        The panel whose labeled lines fill the legend. Defaults to the
        figure's first panel. When panels share a legend, choose the panel
        that shows every entry.

    Returns
    -------
    matplotlib.legend.Legend
        The legend.

    Raises
    ------
    ValueError
        If the figure has no panels, or if the chosen panel has no labeled
        lines.
    """
    if ax is None:
        if not fig.axes:
            raise ValueError("The figure has no panels")
        ax = fig.axes[0]
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        raise ValueError("The panel has no labeled lines")
    return fig.legend(handles, labels, loc="outside right center")


def nonzero_abs(values: npt.ArrayLike) -> np.ndarray:
    """Return absolute values with exact zeros replaced by NaN.

    A logarithmic axis can't show zero, and Matplotlib skips NaN, so this
    leaves a gap in the curve where a value is exactly zero.

    Parameters
    ----------
    values : array_like
        Values to plot, of any shape.

    Returns
    -------
    ndarray
        The absolute values, as float64, with NaN where the value was zero.
    """
    magnitudes = np.abs(np.array(values, dtype=np.float64))
    return np.where(magnitudes == 0, np.nan, magnitudes)
