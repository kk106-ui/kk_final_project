"""Execute every supplied notebook from top to bottom."""

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).parents[1]
REFERENCE_NOTEBOOKS = sorted((PROJECT_ROOT / "examples").glob("**/*.ipynb"))
GUIDED_TEMPLATE = PROJECT_ROOT / "notebooks/00-guided-case-study-template.ipynb"
STUDENT_NOTEBOOKS = sorted(
    path
    for path in (PROJECT_ROOT / "notebooks").glob("[0-9][0-9]-*.ipynb")
    if path != GUIDED_TEMPLATE
)
NOTEBOOKS = [*REFERENCE_NOTEBOOKS, GUIDED_TEMPLATE, *STUDENT_NOTEBOOKS]
CASE_STUDY_SECTIONS = (
    "Investigation contract",
    "Data provenance and fitness for purpose",
    "Purposeful exploration",
    "Experimental boundaries and baseline",
    "Mathematical model",
    "Student implementation and verification",
    "Results, uncertainty, and practical meaning",
    "Failure analysis",
    "Conclusion and production decision",
)


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_has_case_study_structure(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    markdown = [cell for cell in notebook.cells if cell.cell_type == "markdown"]
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    source = "\n".join(cell.source for cell in code)

    assert len(markdown) >= 3
    assert len(code) >= 2
    assert markdown[0].source.startswith("# ")
    assert "dsm_project" in source


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_math_delimiters_are_balanced(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type != "markdown":
            continue
        lines = [line.strip() for line in cell.source.splitlines()]
        assert "[" not in lines, "Use $$ rather than a bare [ math delimiter"
        assert "]" not in lines, "Use $$ rather than a bare ] math delimiter"
        assert cell.source.count("$$") % 2 == 0


@pytest.mark.parametrize(
    "notebook_path", REFERENCE_NOTEBOOKS, ids=lambda path: path.name
)
def test_reference_notebook_explains_student_transfer(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    introduction = notebook.cells[0].source

    assert "**What this example models.**" in introduction
    assert "**Your project version.**" in introduction


def test_project_has_its_six_student_notebooks() -> None:
    names = [path.name[:2] for path in STUDENT_NOTEBOOKS]
    assert names == ["01", "02", "03", "04", "05", "06"]


@pytest.mark.parametrize("notebook_path", STUDENT_NOTEBOOKS, ids=lambda path: path.name)
def test_student_notebook_tells_the_complete_case_study(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    markdown = "\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "markdown"
    )
    code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")

    for number, section in enumerate(CASE_STUDY_SECTIONS, start=1):
        assert f"## {number}. {section}" in markdown, section
    assert "STUDENT WORK" not in markdown
    assert "Governing question" in notebook.cells[0].source
    # Reusable behaviour is imported from the package, never pointed at the
    # template example configuration or at a private absolute path.
    assert "from dsm_project" in code
    assert "configs/fitness.toml" in code
    assert "configs/example.toml" not in code
    assert "/Users/" not in code


def test_guided_template_contains_complete_applied_story() -> None:
    notebook = nbformat.read(GUIDED_TEMPLATE, as_version=4)
    markdown = "\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "markdown"
    )
    required_sections = (
        "Investigation contract",
        "Data provenance and fitness for purpose",
        "Purposeful exploration",
        "Experimental boundaries and baseline",
        "Mathematical model",
        "Student implementation and verification",
        "Results, uncertainty, and practical meaning",
        "Failure analysis",
        "Conclusion and production decision",
        "Definition of done",
    )

    for section in required_sections:
        assert section in markdown
    assert "real-world or scientific question" in markdown


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_executes_from_a_clean_kernel(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=180,
        kernel_name="dsm-project",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    )

    client.execute()
