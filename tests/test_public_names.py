"""Public module names, the experimental package, and the 0.6 move shims.

The documentation imports ``tinytt.backend``, ``tinytt.functional`` and
``tinytt.linesearch``; before 0.6 it imported the underscore modules, which a
user reads as "not for me".  The public names are aliases of the same module
objects, and that identity is what these tests pin: a copy would split state
such as the default device between the two.
"""

from __future__ import annotations

import importlib
import sys
import warnings

import pytest

import tinytt as tt


@pytest.mark.parametrize(
    "public,private",
    [("backend", "_backend"), ("functional", "_functional"), ("linesearch", "_linesearch")],
)
def test_the_public_name_is_the_private_module_itself(public, private):
    module = importlib.import_module(f"tinytt.{public}")
    assert module is importlib.import_module(f"tinytt.{private}")
    assert getattr(tt, public) is module
    assert sys.modules[f"tinytt.{public}"] is module


def test_documented_solver_names_exist():
    """The README listed tt.solvers.gmres_restart and BiCGSTAB_reset before
    either was importable from there."""
    from tinytt._iterative_solvers import BiCGSTAB_reset, cg, gmres, gmres_restart

    assert tt.solvers.gmres_restart is gmres_restart
    assert tt.solvers.BiCGSTAB_reset is BiCGSTAB_reset
    assert tt.solvers.gmres is gmres
    assert tt.solvers.cg is cg
    assert tt.round_tt is importlib.import_module("tinytt._decomposition").round_tt


def test_importing_tinytt_does_not_import_experimental():
    """The core package stays independent of the experimental one."""
    code = (
        "import sys, tinytt, tinytt.manifold, tinytt.bug\n"
        "assert not any(m.startswith('tinytt.experimental') for m in sys.modules), "
        "sorted(m for m in sys.modules if 'experimental' in m)\n"
    )
    import subprocess

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_experimental_exports():
    import tinytt.experimental as ex
    from tinytt.experimental.clora import CLoRAModel
    from tinytt.experimental.momentum import DFIMomentum, DFOMomentum, bug_with_momentum

    assert ex.CLoRAModel is CLoRAModel
    assert ex.DFIMomentum is DFIMomentum and ex.DFOMomentum is DFOMomentum
    assert ex.bug_with_momentum is bug_with_momentum


# ---------------------------------------------------------------------------
# the pre-0.6 locations: they warned through 0.6 and are gone in 0.7
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["tinytt.clora", "tinytt.manifold.momentum"])
def test_the_old_modules_are_removed(name):
    sys.modules.pop(name, None)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(name)


@pytest.mark.parametrize(
    "module, name",
    [
        ("tinytt.manifold", "DFIMomentum"),
        ("tinytt.manifold", "DFOMomentum"),
        ("tinytt.bug", "bug_with_momentum"),
    ],
)
def test_the_old_names_are_removed(module, name):
    mod = importlib.import_module(module)
    assert not hasattr(mod, name)


@pytest.mark.parametrize("module", ["tinytt.manifold", "tinytt.bug"])
def test_unknown_attributes_still_raise(module):
    mod = importlib.import_module(module)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(AttributeError, match="no_such_name"):
            _ = mod.no_such_name


def test_version_agrees_with_pyproject_and_changelog():
    import re
    from pathlib import Path

    import tinytt

    root = Path(__file__).resolve().parents[1]
    declared = re.search(r'^version = "([^"]+)"', (root / "pyproject.toml").read_text(), re.M)
    assert declared and declared.group(1) == tinytt.__version__
    changelog = (root / "CHANGELOG.md").read_text()
    first = re.search(r"^## (\S+)", changelog, re.M)
    assert first and first.group(1) == tinytt.__version__, "newest CHANGELOG section"
