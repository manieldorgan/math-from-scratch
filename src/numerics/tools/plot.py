"""General plotting helper functions."""

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend

__all__ = ["method_label", "outside_legend"]

# Display name for every method name used in the package
_LABELS = {
    "unshifted": "Unshifted",
    "shifted": "Shifted",
    "shifted_deflation": "Shifted with deflation",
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
