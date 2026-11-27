# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The package boundary between user-facing code and backend (docs/contributing/code-style.md).

* Private names (leading underscore) and private modules or subpackages (the step modules ``_step``, ``_sections``)
  are used only inside the top-level subpackage that defines them (``trajlab.processing``, ``trajlab.config``, ...),
  whether imported by name (``from m import _f``) or reached through a module (``import m``; ``m._f``).
* The private packages and helpers of the refactoring of the processing backend are not used by code outside the
  package either (``applications/``, ``examples/``, the documentation scripts). Older private names that the
  applications still use (e.g. ``follower_windows._lane1_frames``) are not checked there yet.
* Every package declares its public names in ``__all__``, and every name listed in any module's ``__all__`` exists.

These packages and helpers are listed explicitly, so that a rename that drops one of them from the generic checks
(or a move out of its package) is noticed.

``__all__`` in private modules: the step modules of ``trajlab.processing`` (``<step>/_step.py``,
``lanes/_*_step.py``) list the names that ``trajlab.processing.pipeline`` re-exports (its constants and public helpers)
and are empty otherwise, so the re-exports are explicit; the section modules in ``trajlab.config._sections`` have none,
because every class they define is public under ``trajlab.config`` (whose ``__all__`` is the one the API reference
shows) and the API reference skips private packages.
"""

import ast
import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
PACKAGE = SRC / "trajlab"
#: Code that uses trajlab from outside the package.
OUTSIDE = (ROOT / "applications", ROOT / "examples", ROOT / "docs")

#: Imports across the boundary that stay for now, each with its reason.
BOUNDARY_EXCEPTIONS = {
    # the synthetic test battery reuses the noise generator of the synthetic data; io/synthetic.py is changed on an
    # open branch and gets a public name when that branch is merged
    ("trajlab.analysis.quality.synthetic_battery", "trajlab.io.synthetic", "_stream"),
}
#: Experimental modules that run private passes of the backend directly, each with its reason. They are exempt from
#: the checks of private names and helpers for the names listed here only.
EXPERIMENTAL_BACKEND_IMPORTS = {
    # the I-24 stitching runs the passes of the stitching cascade stage by stage with its own candidate search; the
    # cascade's pass functions are private to trajlab.processing until they get public names
    "trajlab.experimental.i24_stitching.stitching": (
        "trajlab.processing.stitching.cascade",
        {
            "_ADMISSIBLE_BELOW", "_NO_LINK_COST", "_bridge_pair", "_cascade_stage", "_check_no_data_loss",
            "_fragment_ends", "_FragmentEnds", "_join_fragments", "_link_record", "_overlap_cost_metre",
            "_overlap_cost_sigma", "_overlap_residuals",
        },
    ),
}  # fmt: skip


def _experimental_exempt(importer: str, module: str, name: str) -> bool:
    entry = EXPERIMENTAL_BACKEND_IMPORTS.get(importer)
    return entry is not None and module == entry[0] and name in entry[1]


#: Packages without __all__ for now, each with its reason.
ALL_EXCEPTIONS = {
    "trajlab.io.readers",  # the reader registry is changed on an open branch; __all__ follows with its merge
}

#: Private packages and modules of the refactored backend and the top-level package they belong to.
PRIVATE_PACKAGES = {
    "trajlab.processing._common": "trajlab.processing",
    "trajlab.processing._config_adapter": "trajlab.processing",
    "trajlab.config._sections": "trajlab.config",
}
#: Private helpers of the refactored backend: (module, name). Each stays inside its top-level package.
PRIVATE_HELPERS = [
    # Montanino-Punzo with MontaninoPunzoConfig
    ("trajlab.processing.kinematics.montanino_punzo", "_track_kinematics"),
    ("trajlab.processing.kinematics.montanino_punzo", "_flat_config"),
    ("trajlab.processing.kinematics.montanino_punzo", "_mp_reconstruct_vehicle_flat"),
    # stitching cascade stages as functions
    ("trajlab.processing.stitching.cascade", "_cascade_stage"),
    ("trajlab.processing.stitching.cascade", "_fragment_ends"),
    ("trajlab.processing.stitching.cascade", "_gap_costs"),
    ("trajlab.processing.stitching.cascade", "_overlap_costs"),
    ("trajlab.processing.stitching.cascade", "_pair_costs"),
    ("trajlab.processing.stitching.cascade", "_assign_pairs"),
    ("trajlab.processing.stitching.cascade", "_join_fragments"),
    ("trajlab.processing.stitching.cascade", "_stitch_trajectories_flat"),
    # rolling lane tracker and in-lane conflict resolution in named steps
    ("trajlab.processing.lanes.geometry", "_window_centres"),
    ("trajlab.processing.lanes.geometry", "_free_gmm_centres"),
    ("trajlab.processing.lanes.geometry", "_label_samples"),
    ("trajlab.processing.lanes.correction", "_resolve_overlaps"),
    ("trajlab.processing.lanes.correction", "_best_lane_pair"),
    # orchestrator and the step bodies
    ("trajlab.processing.pipeline", "_dispatch_legacy_form"),
    ("trajlab.processing.pipeline", "_run_pipeline_legacy"),
    ("trajlab.processing.pipeline", "_run_projection"),
    ("trajlab.processing.pipeline", "_run_perspective"),
    ("trajlab.processing.pipeline", "_run_kinematics"),
    ("trajlab.processing.pipeline", "_run_lane_correction"),
    ("trajlab.processing.pipeline", "_run_surroundings"),
]
try:  # helpers of the code that is not published
    from tests.private.release_lists import PRIVATE_HELPERS as _UNPUBLISHED_HELPERS
except ImportError:  # the published repository
    _UNPUBLISHED_HELPERS = []
PRIVATE_HELPERS += _UNPUBLISHED_HELPERS


def _module_name(path: Path) -> str:
    return ".".join(path.relative_to(SRC).with_suffix("").parts).removesuffix(".__init__")


def _top(module: str) -> str:
    parts = module.split(".")
    return ".".join(parts[:2])


def _is_private(module: str, name: str) -> bool:
    if name.startswith("__") and name.endswith("__"):
        return False  # dunder names such as __version__ are public
    return name.startswith("_") or any(part.startswith("_") for part in module.split(".")[1:])


def _is_module(dotted: str) -> bool:
    path = SRC.joinpath(*dotted.split("."))
    return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()


def _imports_of(tree: ast.AST):
    """Yield ``(module, name)`` for every trajlab name a file uses: imports and attributes of imported modules."""
    module_aliases = {}  # local name -> trajlab module it is bound to
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("trajlab"):
            for alias in node.names:
                yield node.module, alias.name
                if _is_module(f"{node.module}.{alias.name}"):
                    module_aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("trajlab."):
                    yield alias.name, ""
                    if alias.asname:
                        module_aliases[alias.asname] = alias.name
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in module_aliases:
            if node.attr.startswith("_") and not node.attr.startswith("__"):
                yield module_aliases[node.value.id], node.attr


def _imports():
    for path in sorted(PACKAGE.rglob("*.py")):
        importer = _module_name(path)
        for module, name in _imports_of(ast.parse(path.read_text(encoding="utf-8"))):
            yield importer, module, name


#: Prefixes of the code that is not published (``tools/private_paths.txt``, absent in the published repository): its
#: study scripts run at their own commits and are not checked here.
_PRIVATE_LIST = ROOT / "tools" / "private_paths.txt"
UNPUBLISHED = tuple(
    line.strip()
    for line in (_PRIVATE_LIST.read_text(encoding="utf-8").splitlines() if _PRIVATE_LIST.exists() else [])
    if line.strip() and not line.startswith("#")
)


def _outside_imports():
    for folder in OUTSIDE:
        for path in sorted(folder.rglob("*.py")):
            user = path.relative_to(ROOT).as_posix()
            if user.startswith(UNPUBLISHED):
                continue
            for module, name in _imports_of(ast.parse(path.read_text(encoding="utf-8"))):
                yield user, module, name


def test_private_names_stay_inside_their_package():
    crossing = [
        (importer, module, name)
        for importer, module, name in _imports()
        if _top(importer) != _top(module)
        and _is_private(module, name)
        and (importer, module, name) not in BOUNDARY_EXCEPTIONS
        and not _experimental_exempt(importer, module, name)
    ]
    assert crossing == [], "private names used across packages: " + ", ".join(f"{i} <- {m}.{n}" for i, m, n in crossing)


@pytest.mark.parametrize("package", sorted(PRIVATE_PACKAGES))
def test_private_package_is_used_only_by_its_top_level_package(package):
    home = PRIVATE_PACKAGES[package]
    importlib.import_module(package)
    users = {importer for importer, module, _ in _imports() if module == package or module.startswith(package + ".")}
    assert users, f"{package} is imported nowhere; remove it from PRIVATE_PACKAGES"
    outside = sorted(user for user in users if _top(user) != home)
    assert outside == [], f"{package} is used outside {home}: {outside}"
    outside_users = sorted({u for u, m, _ in _outside_imports() if m == package or m.startswith(package + ".")})
    assert outside_users == [], f"{package} is used outside trajlab: {outside_users}"


@pytest.mark.parametrize(("module", "name"), PRIVATE_HELPERS, ids=[f"{m}.{n}" for m, n in PRIVATE_HELPERS])
def test_private_helper_is_used_only_inside_its_top_level_package(module, name):
    assert hasattr(importlib.import_module(module), name), f"{module}.{name} no longer exists; update PRIVATE_HELPERS"
    users = sorted(importer for importer, m, n in _imports() if m == module and n == name)
    outside = [user for user in users if _top(user) != _top(module) and not _experimental_exempt(user, module, name)]
    assert outside == [], f"{module}.{name} is used outside {_top(module)}: {outside}"
    outside_users = sorted(u for u, m, n in _outside_imports() if m == module and n == name)
    assert outside_users == [], f"{module}.{name} is used outside trajlab: {outside_users}"


def _packages():
    return sorted(_module_name(p) for p in PACKAGE.rglob("__init__.py"))


@pytest.mark.parametrize("package", _packages())
def test_every_package_declares_its_public_names(package):
    if package in ALL_EXCEPTIONS:
        pytest.skip(ALL_EXCEPTIONS and "listed in ALL_EXCEPTIONS")
    module = importlib.import_module(package)
    assert hasattr(module, "__all__"), f"{package} has no __all__"
    missing = [name for name in module.__all__ if not hasattr(module, name)]
    assert missing == [], f"{package}.__all__ lists names it does not define: {missing}"


def _declares_all(path: Path) -> bool:
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        targets = (
            node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        )
        if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
            return True
    return False


@pytest.mark.parametrize("module_name", [_module_name(p) for p in sorted(PACKAGE.rglob("*.py")) if _declares_all(p)])
def test_every_name_in_a_modules_all_exists(module_name):
    module = importlib.import_module(module_name)
    missing = [name for name in module.__all__ if not hasattr(module, name)]
    assert missing == [], f"{module_name}.__all__ lists names it does not define: {missing}"


def test_private_step_modules_list_only_what_the_orchestrator_re_exports():
    pipeline = importlib.import_module("trajlab.processing.pipeline")
    step_modules = [name for name in PRIVATE_PACKAGES if name.startswith("trajlab.processing.")]
    for name in step_modules:
        module = importlib.import_module(name)
        listed = list(getattr(module, "__all__", []))
        private = [name for name in listed if name.startswith("_")]
        assert private == [], f"{module.__name__}.__all__ lists private names: {private}"
        if module.__name__ != "trajlab.processing._common":
            not_reexported = [name for name in listed if name not in pipeline.__all__]
            assert not_reexported == [], f"{module.__name__}.__all__: not re-exported by pipeline: {not_reexported}"


def test_exceptions_are_still_needed():
    used = set(_imports())
    stale = [e for e in BOUNDARY_EXCEPTIONS if e not in used]
    assert stale == [], f"remove these entries from BOUNDARY_EXCEPTIONS: {stale}"
