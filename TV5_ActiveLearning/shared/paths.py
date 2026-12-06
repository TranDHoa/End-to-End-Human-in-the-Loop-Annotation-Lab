"""Canonical locations of the repository, resolved once.

Every path used by TV5 is derived from this module, so the module can be
moved, renamed or checked out anywhere without touching business logic.

Layout contract
---------------
::

    <project root>/                       # End-to-End-Human-in-the-Loop-Annotation-Lab
    ├── config/classes.json              # shared taxonomy (owned by TV1)
    ├── scripts/04_update_al_round.py    # TV1 release script
    ├── dataset/                         # DVC-tracked data (owned by TV1)
    ├── TV5_ActiveLearning/              # SOURCE - committed
    │   ├── configs/                     #   dataset registry + algorithm parameters
    │   ├── pillar_0_entrypoint/ .. pillar_3_core/
    │   ├── shared/                      #   types, config loader, io helpers, paths
    │   ├── scripts/                     #   CLI entry points
    │   ├── docs/                        #   specifications
    │   └── tests/                       #   unit + contract tests
    └── TV5_ActiveLearning_TMP/          # RUNTIME - never committed
        ├── outputs/round_N/             #   the artefacts of a round
        └── work/                        #   mock datasets, caches, raw predictions

Rule of thumb
-------------
* **Source**   -> ``TV5_ActiveLearning/``            -> committed.
* **Runtime**  -> ``TV5_ActiveLearning_TMP/``         -> never committed.
"""
from __future__ import annotations

from pathlib import Path

#: Directory of the ``TV5_ActiveLearning`` package itself.
PACKAGE_ROOT = Path(__file__).resolve().parents[1]

#: Root of the repository (the parent of the package).
PROJECT_ROOT = PACKAGE_ROOT.parent

#: Runtime area, kept outside the source module on purpose.
TMP_ROOT = PROJECT_ROOT / "TV5_ActiveLearning_TMP"


# --- source (committed) -----------------------------------------------------
CONFIG_DIR = PACKAGE_ROOT / "configs"
DEFAULT_AL_CONFIG = CONFIG_DIR / "active_learning.yaml"
DEFAULT_DATASETS_CONFIG = CONFIG_DIR / "datasets.yaml"
DOCS_DIR = PACKAGE_ROOT / "docs"
SCRIPTS_DIR = PACKAGE_ROOT / "scripts"
TESTS_DIR = PACKAGE_ROOT / "tests"

# --- shared data owned by other modules -------------------------------------
TAXONOMY_PATH = PROJECT_ROOT / "config" / "classes.json"
DATASET_DIR = PROJECT_ROOT / "dataset"

# --- runtime (never committed) ----------------------------------------------
OUTPUTS_DIR = TMP_ROOT / "outputs"
WORK_DIR = TMP_ROOT / "work"


def round_output_dir(round_number: int) -> Path:
    """Directory holding the artefacts of one round."""
    return OUTPUTS_DIR / f"round_{int(round_number)}"


def round_work_dir(round_number: int) -> Path:
    """Scratch directory of one round (mock data, caches, raw predictions)."""
    return WORK_DIR / f"round_{int(round_number)}"


def resolve(path: str | Path | None, *, base: Path | None = None) -> Path:
    """Resolve ``path`` against the project root when it is relative.

    Absolute paths are returned unchanged. This keeps every relative path in
    the YAML files and in the CLI independent of the current working
    directory - the pipeline may call TV5 from anywhere.
    """
    if path is None:
        raise ValueError("path must not be None")
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (base or PROJECT_ROOT) / candidate


def relative_to_project(path: str | Path) -> str:
    """Render ``path`` relative to the project root, in POSIX style.

    Used for the provenance records so that they stay comparable between
    machines and between runs.
    """
    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return candidate.as_posix()


__all__ = [
    "PACKAGE_ROOT",
    "PROJECT_ROOT",
    "TMP_ROOT",
    "CONFIG_DIR",
    "DEFAULT_AL_CONFIG",
    "DEFAULT_DATASETS_CONFIG",
    "DOCS_DIR",
    "SCRIPTS_DIR",
    "TESTS_DIR",
    "TAXONOMY_PATH",
    "DATASET_DIR",
    "OUTPUTS_DIR",
    "WORK_DIR",
    "round_output_dir",
    "round_work_dir",
    "resolve",
    "relative_to_project",
]
