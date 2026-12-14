"""Copy an installed dependency closure into a standalone CPython distribution.

Executed by each source interpreter so its exact, compatible package set is
preserved. No package installer, dependency upgrade or network access runs.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
from importlib import metadata
import json
from pathlib import Path, PurePosixPath
import shutil
import sys

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


# CatKit's isolated adsorption adapter intentionally excludes its obsolete
# database/workflow stack, as specified in docs/BACKEND.zh-CN.md.
ADAPTER_REQUIRES = {"catkit": ["ase", "numpy", "networkx", "spglib", "scipy", "matplotlib"]}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dependency_closure(names, distributions=None):
    available = {}
    for dist in distributions if distributions is not None else metadata.distributions():
        available.setdefault(canonicalize_name(dist.metadata["Name"]), dist)
    selected, extras, queue = {}, {}, deque(names)
    environment = default_environment()
    while queue:
        requirement = Requirement(queue.popleft())
        name = canonicalize_name(requirement.name)
        dist = available.get(name)
        if dist is None:
            raise ValueError(f"Build environment lacks {requirement}")
        if requirement.specifier and not requirement.specifier.contains(dist.version, prereleases=True):
            raise ValueError(f"Incompatible build dependency: {requirement}, installed {dist.version}")
        requested = set(requirement.extras)
        if name in selected and requested <= extras[name]:
            continue
        selected[name] = dist
        extras.setdefault(name, set()).update(requested)
        for text in ADAPTER_REQUIRES.get(name, dist.requires or []):
            child = Requirement(text)
            if child.marker and not any(child.marker.evaluate({**environment, "extra": extra})
                                        for extra in {"", *extras[name]}):
                continue
            queue.append(str(child))
    return selected


def copy_runtime(destination, names, extra_paths=(), distribution_sources=()):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    # New directories only: never edit or trim an existing Python environment.
    shutil.copytree(sys.base_prefix, destination,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "site-packages"), symlinks=True)
    site = destination / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    site.mkdir()
    for path in reversed(extra_paths):
        sys.path.insert(0, str(Path(path).resolve()))
    overrides = []
    for value in distribution_sources:
        name, location = value.split("=", 1)
        match = [dist for dist in metadata.distributions(path=[location])
                 if canonicalize_name(dist.metadata["Name"]) == canonicalize_name(name)]
        if len(match) != 1:
            raise ValueError(f"Distribution override is not unique: {value}")
        overrides.extend(match)
    selected = dependency_closure(names, [*overrides, *metadata.distributions()])
    receipt, written = [], {}
    for name, dist in sorted(selected.items()):
        root = Path(dist.locate_file("")).resolve()
        copied = []
        if dist.files is None:
            raise ValueError(f"No installed file manifest for {name}")
        for entry in dist.files:
            relative = PurePosixPath(str(entry))
            # Generated console scripts outside site-packages are not used.
            if relative.is_absolute() or ".." in relative.parts or str(entry).endswith(".pyc"):
                continue
            source = Path(dist.locate_file(entry))
            if not source.is_file():
                raise ValueError(f"Incomplete installed dependency: {source}")
            if not source.resolve().is_relative_to(root):
                raise ValueError(f"Dependency link escapes its distribution: {source}")
            if source.suffix == ".pth" and len(relative.parts) == 1:
                # Absolute developer paths and editable installs cannot be shipped.
                lines = source.read_text(encoding="utf-8").splitlines()
                if any(line.strip() and not line.startswith("#") and
                       (line.startswith("import ") or Path(line).is_absolute()) for line in lines):
                    if name != "setuptools":
                        raise ValueError(f"Non-portable Python path file: {source}")
            target = site / relative
            value = digest(source)
            if target.exists() and digest(target) != value:
                raise ValueError(f"Conflicting distribution payload: {relative}")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            written[str(relative)] = value
            copied.append(str(relative))
        receipt.append({"name": dist.metadata["Name"], "version": dist.version,
                        "license": dist.metadata.get("License-Expression") or dist.metadata.get("License"),
                        "project_urls": dist.metadata.get_all("Project-URL") or [],
                        "adapter_dependencies": ADAPTER_REQUIRES.get(name), "files": copied})
        print(f"Bundled {name}=={dist.version}", flush=True)
    # No user site, inherited PYTHONPATH, developer .pth or editable package is copied.
    (destination / "packages.json").write_text(json.dumps({"packages": receipt, "files": written},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--packages", nargs="+", required=True)
    parser.add_argument("--extra-path", action="append", default=[])
    parser.add_argument("--distribution-source", action="append", default=[])
    args = parser.parse_args(argv)
    copy_runtime(args.destination, args.packages, args.extra_path, args.distribution_source)


if __name__ == "__main__":
    main()
