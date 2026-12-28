"""Saving and loading experiment results and reports."""

from pathlib import Path

import numpy as np


class Report:
    """Collect lines of text, print them, and save them to a file.

    Used by an experiment's analysis script, so that its output can be read
    later without rerunning it. Call the report like `print`. The file is
    written by `save`, or on leaving a `with` block without an error.

    Parameters
    ----------
    path : str or pathlib.Path
        File to write. Its folder is created if it doesn't exist.
    echo : bool, default=True
        If True, every line is also printed.

    Attributes
    ----------
    lines : list of str
        The lines collected so far.

    Examples
    --------
    >>> with Report("results/analysis.txt") as report:
    ...     report("Median steps:", 175)
    Median steps: 175
    """

    def __init__(self, path: str | Path, echo: bool = True) -> None:
        self.path = Path(path)
        self.echo = echo
        self.lines = []

    def __call__(self, *values: object, sep: str = " ") -> None:
        """Add one line, built from the values the way `print` builds it.

        Parameters
        ----------
        *values : object
            Values to write, converted with `str`. No values gives an empty
            line.
        sep : str, default=" "
            Text placed between the values.
        """
        text = sep.join(str(value) for value in values)
        self.lines.append(text)
        if self.echo:
            print(text)

    def save(self) -> None:
        """Write every collected line to the file, replacing its contents."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")

    def __enter__(self) -> "Report":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        # Don't leave a partial report behind if the analysis failed
        if exc_type is None:
            self.save()
        return False


def load_results(path: str | Path) -> dict[str, np.ndarray]:
    """Load every array from an .npz file saved by an experiment.

    Parameters
    ----------
    path : str or pathlib.Path
        The .npz file to read.

    Returns
    -------
    dict of str to ndarray
        The saved arrays, by name. A value saved as a plain number or
        string comes back as a 0-dimensional array.

    Raises
    ------
    FileNotFoundError
        If the file doesn't exist, which usually means that the
        experiment's run script hasn't been run yet.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run the experiment's run.py first."
        )
    with np.load(path) as f:
        return {key: f[key] for key in f.files}
