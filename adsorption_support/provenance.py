"""Small, deterministic provenance helpers for adsorption runs.

The functions in this module deliberately use only the Python standard
library.  In particular, ``replay_argv`` returns argument tokens and never
invokes a subprocess; callers can display or save the command for a later
manual replay.
"""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import sys


PROVENANCE_SCHEMA_VERSION = "adsorption-provenance-1"


def file_identity(path):
    """Return a stable identity for a local input/source file."""
    path = Path(path).expanduser().resolve()
    digest = sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return {"path": str(path), "sha256": digest.hexdigest(), "size_bytes": size}


def package_versions(names=("numpy", "scipy", "pymatgen", "ase", "rdkit")):
    """Resolve installed package versions without importing optional packages."""
    result = {}
    for name in names:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def source_hashes(root, *, script="adsorption-C.py", package="adsorption_support"):
    """Hash the source files that define a generated result."""
    root = Path(root).expanduser().resolve()
    paths = [root / script, *sorted((root / package).glob("*.py"))]
    return {
        path.relative_to(root).as_posix(): file_identity(path)["sha256"]
        for path in paths if path.is_file()
    }


def replay_argv(config, *, script=None, python=None):
    """Build executable argv tokens for a saved effective configuration.

    The returned list is data only.  It is safe to persist in JSON and leaves
    all quoting to the eventual caller's command runner.
    """
    # Keep one mapping for the GUI/task store and for generation metadata so
    # a saved replay command cannot silently drift from the public parser.
    from adsorption_support.task_store import cli_argv

    root = Path(__file__).resolve().parent.parent
    return cli_argv(config, script=script or root / "adsorption-C.py",
                    python=python or sys.executable)


def generation_provenance(poscar, source, *, effective_config=None, root=None):
    """Create the reusable metadata block attached to a generation report."""
    poscar = Path(poscar).expanduser().resolve()
    source = dict(source or {})
    inputs = {"poscar": file_identity(poscar)}
    if source.get("resolved_as") == "local_file" and source.get("source"):
        inputs["molecule_file"] = file_identity(source["source"])
    root = Path(root or Path(__file__).resolve().parent.parent).expanduser().resolve()
    config = deepcopy(dict(effective_config or {}))
    script = root / "adsorption-C.py"
    return {
        "provenance_schema_version": PROVENANCE_SCHEMA_VERSION,
        "input_files": inputs,
        "software": {
            "version": "3.3.1",
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": package_versions(),
            "source_hash_basis": "on_disk_source_at_generation",
            "source_sha256": source_hashes(root),
        },
        "effective_config": config,
        "replay_argv": replay_argv(config, script=script),
    }
