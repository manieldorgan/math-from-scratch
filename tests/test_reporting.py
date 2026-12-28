import numpy as np
import pytest

from numerics.tools.reporting import Report, load_results

# ---------- Report ----------


def test_report_writes_what_it_prints(tmp_path, capsys):
    path = tmp_path / "analysis.txt"
    with Report(path) as report:
        report("Median steps:", 175)
        report()
        report("a", "b", sep=", ")
    expected = "Median steps: 175\n\na, b\n"
    assert path.read_text(encoding="utf-8") == expected
    assert capsys.readouterr().out == expected


def test_report_without_echo_prints_nothing(tmp_path, capsys):
    path = tmp_path / "analysis.txt"
    with Report(path, echo=False) as report:
        report("quiet")
    assert path.read_text(encoding="utf-8") == "quiet\n"
    assert capsys.readouterr().out == ""


def test_report_creates_missing_folder(tmp_path):
    path = tmp_path / "results" / "analysis.txt"
    with Report(path, echo=False) as report:
        report("line")
    assert path.exists()


def test_report_replaces_old_file(tmp_path):
    path = tmp_path / "analysis.txt"
    path.write_text("old contents\n", encoding="utf-8")
    with Report(path, echo=False) as report:
        report("new")
    assert path.read_text(encoding="utf-8") == "new\n"


def test_report_save_without_with_block(tmp_path):
    path = tmp_path / "analysis.txt"
    report = Report(path, echo=False)
    report("line")
    assert not path.exists()
    report.save()
    assert path.read_text(encoding="utf-8") == "line\n"


# If the analysis fails partway, the old file must be left alone
def test_report_is_not_written_after_an_error(tmp_path):
    path = tmp_path / "analysis.txt"
    path.write_text("old contents\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        with Report(path, echo=False) as report:
            report("partial")
            raise RuntimeError("analysis failed")
    assert path.read_text(encoding="utf-8") == "old contents\n"


def test_report_converts_values_like_print(tmp_path):
    path = tmp_path / "analysis.txt"
    with Report(path, echo=False) as report:
        report(np.array([1, 2]), 0.5, None)
    assert path.read_text(encoding="utf-8") == "[1 2] 0.5 None\n"


# ---------- load_results ----------


def test_load_results_returns_every_array(tmp_path):
    path = tmp_path / "results.npz"
    np.savez(
        path, seed=0, steps=np.array([1.0, 2.0]), names=np.array(["a", "b"])
    )
    results = load_results(path)
    assert set(results) == {"seed", "steps", "names"}
    assert int(results["seed"]) == 0
    assert np.array_equal(results["steps"], [1.0, 2.0])
    assert list(results["names"]) == ["a", "b"]


# The arrays must still be usable after the file has been closed
def test_load_results_arrays_outlive_the_file(tmp_path):
    path = tmp_path / "results.npz"
    np.savez(path, steps=np.arange(5))
    results = load_results(path)
    path.unlink()
    assert results["steps"].sum() == 10


def test_load_results_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="run.py first"):
        load_results(tmp_path / "results.npz")
