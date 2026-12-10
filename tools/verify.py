"""Run independent test groups in separate interpreters with temporary outputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "adsorption_support" / "tests"
RENDER = {"test_viewer.py", "test_viewer_performance.py", "test_preview_worker.py", "test_selection_preview.py", "test_native_results.py"}
TK_ADAPTERS = {"test_file_drop.py", "test_input_preflight.py", "test_input_selection_logic.py"}


def group_for(path):
    if path.name == "test_x11_raster.py":
        return "x11"
    if path.name in RENDER:
        return "render"
    if path.name.startswith(("test_gui", "test_queue")):
        return "gui"
    return "core"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("core", "headless", "gui", "render", "all"), nargs="?", default="core")
    parser.add_argument("--skip-lint", action="store_true")
    args = parser.parse_args(argv)
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    groups = {"all": ("core", "gui", "render", "x11"),
              "render": ("render", "x11")}.get(args.group, (args.group,))
    with tempfile.TemporaryDirectory(prefix="adsorption-verify-") as directory:
        root = Path(directory)
        if not args.skip_lint:
            code = subprocess.call([sys.executable, "-m", "ruff", "check", "--no-cache", "."],
                                   cwd=ROOT, env=environment)
            if code:
                return code
        for group in groups:
            files = [str(path.relative_to(ROOT)) for path in sorted(TESTS.glob("test_*.py"))
                     if group_for(path) == ("core" if group == "headless" else group)
                     and (group != "headless" or path.name not in TK_ADAPTERS)]
            command = [sys.executable, "-m", "pytest", *files, "-q", "-p", "no:cacheprovider",
                       f"--basetemp={root / group}"]
            print(f"Checking {group}: {len(files)} test modules", flush=True)
            code = subprocess.call(command, cwd=ROOT, env=environment)
            if code:
                return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
