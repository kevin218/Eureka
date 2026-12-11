"""Shared pytest configuration for Eureka tests."""
import os
import sys
import tempfile
from pathlib import Path

import pytest

# Import this checkout before regression fixtures and test modules load.
CHECKOUT_SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(CHECKOUT_SRC))

# Changing sys.path cannot replace modules imported before pytest started.
# Reject mixed or installed-package runs before they can refresh references.
for module_name, module in tuple(sys.modules.items()):
    if module_name == 'eureka' or module_name.startswith('eureka.'):
        module_file = getattr(module, '__file__', None)
        if module_file and not Path(module_file).resolve().is_relative_to(
                CHECKOUT_SRC):
            raise pytest.UsageError(
                f'{module_name} was already imported from {module_file}. '
                'Set PYTHONPATH to this checkout\'s src directory before '
                'importing Eureka or invoking pytest.')

# Set this before test modules and regression fixtures import Matplotlib.
# Respect an explicit configuration directory supplied by the caller.
os.environ.setdefault('MPLCONFIGDIR', tempfile.gettempdir())

# Import Matplotlib only after MPLCONFIGDIR is set, then render test figures
# without requiring a GUI or a working Tk installation.
import matplotlib  # noqa: E402

matplotlib.use("Agg")


def pytest_addoption(parser):
    """Register options used by Eureka's integration tests."""
    parser.addoption(
        "--keep-s3-output",
        action="store_true",
        default=False,
        help=("Preserve Stage 3 output directories after integration tests. "
              "Use this only when creating or inspecting regression "
              "reference data."),
    )
    parser.addoption(
        "--keep-s2-output",
        action="store_true",
        default=False,
        help=("Preserve Stage 2 output directories after integration tests. "
              "Use this only when preparing fixed Stage 2 inputs for Stage "
              "3 regression tests."),
    )
    parser.addoption(
        "--overwrite-ref-files",
        "--overwrite_ref_files",
        action="store_true",
        dest="overwrite_ref_files",
        default=False,
        help=("Replace the selected regression-test reference files with "
              "their current outputs after an interactive confirmation."),
    )
    parser.addoption(
        "--keep-s4-output",
        action="store_true",
        default=False,
        help=("Preserve Stage 4 output directories after integration tests. "
              "Use this only when creating or inspecting regression "
              "reference data."),
    )


@pytest.fixture
def keep_s3_output(pytestconfig):
    """Whether a test should retain its generated Stage 3 products."""
    return pytestconfig.getoption("--keep-s3-output")


@pytest.fixture
def keep_s2_output(pytestconfig):
    """Whether a test should retain its generated Stage 2 products."""
    return pytestconfig.getoption("--keep-s2-output")


@pytest.fixture(scope="session")
def overwrite_ref_files(pytestconfig):
    """Confirm whether selected regression references may be overwritten."""
    if not pytestconfig.getoption("overwrite_ref_files"):
        return False

    stdin = sys.__stdin__
    stderr = sys.__stderr__
    if not stdin.isatty():
        raise pytest.UsageError(
            "--overwrite-ref-files requires an interactive terminal so its "
            "confirmation prompt cannot be bypassed."
        )

    stderr.write(
        "\nWARNING: This run will replace the Git-tracked reference file(s) "
        "for every selected regression case. Review the resulting Git diff "
        "before committing.\n"
        "Type OVERWRITE to continue: "
    )
    stderr.flush()
    if stdin.readline().strip() != "OVERWRITE":
        raise pytest.UsageError("Reference overwrite cancelled.")
    return True


@pytest.fixture
def keep_s4_output(pytestconfig):
    """Whether a test should retain its generated Stage 4 products."""
    return pytestconfig.getoption("--keep-s4-output")


# Collection groups, run in this order so that ``pytest -x`` stops on a cheap
# failure before the slow instrument end-to-end tests start.
FIRST_FILES = ('test_general.py', 'test_lightcurve_fitting.py')
JAX_FILES = ('test_jax_models.py', 'test_jax_compilation.py')
# The NIRSpec-based tests share data directories, so keep this order fixed.
END_TO_END_FILES = ('test_MIRI.py', 'test_NIRCam.py', 'test_NIRSpec.py',
                    'test_Photometry_NIRCam.py', 'test_WFC3.py',
                    'test_NIRISS.py', 'test_S3opt.py', 'test_S4cal.py')


def collection_order_key(item):
    """Return the sort key that places an item in its collection group.

    Parameters
    ----------
    item : pytest.Item
        A collected test item.

    Returns
    -------
    tuple of int
        The group index followed by the item's position within the group:
        unit tests, general and light-curve fitting tests, other fast tests,
        JAX model and compilation tests, regression tests, and finally the
        instrument end-to-end tests.
    """
    path = Path(str(item.fspath))
    if 'unit' in path.parts:
        return (0, 0)
    if path.name in FIRST_FILES:
        return (1, FIRST_FILES.index(path.name))
    if path.name in JAX_FILES:
        return (3, JAX_FILES.index(path.name))
    if 'RegressionTests' in path.parts:
        return (4, 0)
    if path.name in END_TO_END_FILES:
        return (5, END_TO_END_FILES.index(path.name))
    return (2, 0)


def pytest_collection_modifyitems(session, config, items):
    """Run fast tests first and the instrument end-to-end tests last.

    Parameters
    ----------
    session : pytest.Session
        The pytest session object.
    config : pytest.Config
        The pytest config object.
    items : List[pytest.Item]
        List of item objects.
    """
    # The sort is stable, so tests keep their collection order in a group.
    items.sort(key=collection_order_key)
