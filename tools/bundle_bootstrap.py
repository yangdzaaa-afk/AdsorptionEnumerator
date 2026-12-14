"""Entry point for a self-contained release (also usable after moving it)."""
from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys


def main():
    root = Path(__file__).resolve().parent
    os.environ.pop("PYTHONPATH", None)
    os.environ.pop("PYTHONHOME", None)
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    cache = Path.home() / "Library" / "Caches" / "AdsorptionEnumerator"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache / "numba"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    sys.path.insert(0, str(root))
    if "--verify-bundle" in sys.argv:
        import hashlib
        import json
        data = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
        for relative, expected in data["files"].items():
            with (root / relative).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"程序文件校验不符：{relative}")
        print(f"Verified {len(data['files'])} bundled files.")
        return
    sys.argv[0] = str(root / "adsorption-C.py")
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
