"""Build a movable macOS arm64 application with all desktop/scientific dependencies.

All dependencies and model weights must already exist in the build inputs.
The resulting application does not run pip, download assets or invoke clang.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import plistlib
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MAIN_PACKAGES = ["numpy", "scipy", "matplotlib", "pymatgen", "ase", "rdkit", "dscribe",
                 "vtk", "PySide6-Essentials", "tkinterdnd2", "xlsxwriter", "pubchempy[ssl]",
                 "CatKit==0.5.4", "acat==2.0.3", "autoadsorbate==0.2.5", "asap3==3.13.11", "dftd3[ase]"]
MODEL_PACKAGES = ["mace-torch==0.3.16", "torch==2.5.1", "dftd3[ase]"]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(arguments, **kwargs):
    subprocess.run([str(value) for value in arguments], check=True, **kwargs)


def copy_application(root):
    """Copy the reviewed application payload without local environments or inputs."""
    # Only tracked application files; never package tasks, credentials or user structures.
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    for relative in paths:
        if not relative or relative.startswith((".github/", "adsorption_support/tests/")):
            continue
        source = ROOT / relative
        if not source.is_file():
            continue
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    shutil.copy2(ROOT / "tools/bundle_bootstrap.py", root / "bundle_bootstrap.py")


def seal(root):
    for path in root.rglob("*"):
        if path.is_symlink() and not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Non-portable release link: {path}")
    native = root / "native/editor.dylib"
    data = {"schema_version": "adsorption-bundle-1", "platform": "macos-arm64",
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
            "uncommitted_source": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
            "native_editor": "native/editor.dylib", "native_editor_sha256": digest(native),
            "model_config": ".backends/backend-bundled-models.json",
            "files": {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*"))
                      if p.is_file() and not p.is_symlink() and p != root / "bundle.json"}}
    (root / "bundle.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build(args):
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise ValueError("This target must be built and tested on macOS arm64.")
    if args.output.exists():
        raise FileExistsError(args.output)
    models = json.loads(args.models.read_text(encoding="utf-8"))
    for model in models["models"]:
        if not Path(model["source"]).is_file() or digest(model["source"]) != model["sha256"]:
            raise ValueError(f"Missing or changed build model: {model['name']}")
    args.output.mkdir(parents=True)
    app = args.output / "AdsorptionEnumerator.app"
    contents = app / "Contents"
    root = contents / "Resources" / "app"
    root.mkdir(parents=True)
    copy_application(root)
    for python, destination, packages, extras in (
        (sys.executable, root / "runtime/main", MAIN_PACKAGES,
         [ROOT / ".backends/catkit", ROOT / ".backends/site-tools", ROOT / ".backends/dispersion"]),
        (args.model_python, root / "runtime/mace", MODEL_PACKAGES, [ROOT / ".backends/dispersion"]),
    ):
        prepared = args.prepared_runtimes / destination.name if args.prepared_runtimes else None
        if prepared is not None:
            if not (prepared / "packages.json").is_file():
                raise ValueError(f"Prepared runtime is incomplete: {prepared}")
            destination.parent.mkdir(exist_ok=True)
            shutil.move(prepared, destination)
            continue
        command = [python, "-B", ROOT / "tools/bundle_environment.py", destination, "--packages", *packages]
        for extra in extras:
            command += ["--extra-path", extra]
        if destination.name == "mace":
            for source in args.model_distribution_source:
                command += ["--distribution-source", source]
        run(command)
    native = root / "native/editor.dylib"
    run(["clang", "-dynamiclib", "-fobjc-arc", "-framework", "Cocoa", "-framework", "WebKit",
         "-mmacosx-version-min=12.0", ROOT / "native/ketcher_webview.m", "-o", native])
    run(["codesign", "--force", "--sign", "-", native])
    configured = []
    for model in models["models"]:
        target = root / "models" / Path(model["source"]).name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(model["source"], target)
        config = dict(model["config"], path="../models/" + target.name,
                      python="../runtime/mace/bin/python3.12", expected_sha256=model["sha256"])
        configured.append(config)
    backends = root / ".backends"
    backends.mkdir()
    # Installation includes the models; selecting a model remains explicit.
    (backends / "backend-bundled-models.json").write_text(json.dumps({"models": configured},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sources = root / "ThirdPartySources"
    shutil.copytree(args.sources, sources)
    (root / "models/SOURCES.json").write_text(json.dumps({"models": [{k: v for k, v in model.items()
        if k not in {"source", "config"}} for model in models["models"]]},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    seal(root)
    launcher = contents / "MacOS/AdsorptionEnumerator"
    launcher.parent.mkdir()
    launcher.write_text('#!/bin/sh\nTASK_APP_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/../Resources/app" && pwd)"\n'
                        'exec "$TASK_APP_DIR/runtime/main/bin/python3.12" -I -B "$TASK_APP_DIR/bundle_bootstrap.py" "$@"\n',
                        encoding="utf-8")
    launcher.chmod(0o755)
    (contents / "Info.plist").write_bytes(plistlib.dumps({"CFBundleExecutable": "AdsorptionEnumerator",
        "CFBundleIdentifier": "org.adsorptionenumerator.desktop", "CFBundleName": "AdsorptionEnumerator",
        "CFBundlePackageType": "APPL", "CFBundleShortVersionString": "4.2", "NSHighResolutionCapable": True}))
    for mode, python in (("core", root / "runtime/main/bin/python3.12"),
                         ("models", root / "runtime/mace/bin/python3.12"),
                         ("gui", root / "runtime/main/bin/python3.12")):
        run([python, "-I", "-B", ROOT / "tools/verify_bundle.py", mode,
             "--root", root, "--evidence", args.output / "verification"])
    print(f"Ready: {app}", flush=True)
    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-python", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="Local build manifest with checkpoint hashes")
    parser.add_argument("--sources", type=Path, required=True, help="Third-party notices and source archives")
    parser.add_argument("--prepared-runtimes", type=Path, help="Reuse builder-created main/mace runtime trees")
    parser.add_argument("--model-distribution-source", action="append", default=[],
                        help="Use an exact compatible distribution from another audited environment: name=site-packages")
    build(parser.parse_args(argv))


if __name__ == "__main__":
    main()
