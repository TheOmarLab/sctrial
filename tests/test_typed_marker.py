"""The package ships the marker that tells type checkers to read its annotations (PEP 561)."""

from importlib.resources import files


def test_py_typed_marker_is_installed():
    assert files("sctrial").joinpath("py.typed").is_file()
