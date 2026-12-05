"""Locate the repository root from scripts, tests, and notebooks."""

from __future__ import annotations

from pathlib import Path


def find_project_root(start: str | Path | None = None) -> Path:
    """Return the nearest ancestor directory that contains ``pyproject.toml``.

    VS Code starts notebook kernels in the notebook's own folder, while the test
    suite starts them at the repository root. Searching upward lets the same
    notebook cell work in both places without hard-coded ``../`` paths.

    Parameters
    ----------
    start : str or Path, optional
        Directory where the search begins. Defaults to the current directory.

    Returns
    -------
    Path
        Absolute path of the repository root.

    Raises
    ------
    FileNotFoundError
        If no ancestor contains ``pyproject.toml``.
    """

    current = Path.cwd() if start is None else Path(start)
    current = current.resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError(f"No pyproject.toml found above {current}")
