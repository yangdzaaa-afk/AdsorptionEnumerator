"""Pinned, optional Ketcher standalone assets. No download occurs during import."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
from urllib.error import URLError
from urllib.request import Request, urlopen
import zipfile

VERSION = "3.21.0"
ARCHIVE_URL = f"https://github.com/epam/ketcher/releases/download/v{VERSION}/ketcher-standalone-{VERSION}.zip"
ARCHIVE_SHA256 = "215f5ac6cd280342df3ba3a4f8347e9b72c40ec5cc1e1e9fc2751de5b3e5c73c"
SOURCE = f"https://github.com/epam/ketcher/tree/v{VERSION}"


def cache_path():
    from .task_store import default_store_path
    return default_store_path().parent / "editors" / f"ketcher-{VERSION}"


def verified(path):
    try:
        receipt = json.loads((path / "ae-package.json").read_text(encoding="utf-8"))
        if receipt["archive_sha256"] != ARCHIVE_SHA256 or not receipt["files"]:
            return False
        for name, digest in receipt["files"].items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name:
                return False
            file = path / name
            if file.is_symlink() or not file.is_file():
                return False
            if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                return False
        return all(name in receipt["files"] for name in ("index.html", "LICENSE", "NOTICE"))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _download(url, path, cap):
    request = Request(url, headers={"User-Agent": "AdsorptionEnumerator/Ketcher"})
    try:
        with urlopen(request, timeout=30) as response, path.open("xb") as output:
            total = 0
            while chunk := response.read(1 << 20):
                total += len(chunk)
                if total > cap:
                    raise ValueError("下载文件超出预期大小。")
                output.write(chunk)
    except URLError:
        # Use the OS HTTPS transport when this Python's TLS/proxy stack cannot
        # reach GitHub. TLS verification and the archive checksum stay enabled.
        if not shutil.which("curl"):
            raise
        path.unlink(missing_ok=True)
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--proto", "=https", "--retry", "2", "--connect-timeout", "15", "--max-time", "90",
                        "--max-filesize", str(cap), "--output", str(path), url],
                       check=True, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=100)
        if path.stat().st_size > cap:
            raise ValueError("下载文件超出预期大小。")


def unpack(archive, destination):
    """Create a fresh installation, rejecting traversal, links and oversized archives."""
    if destination.exists():
        raise FileExistsError(destination)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Ketcher 安装包校验不符，已保留当前绘图。")
    with zipfile.ZipFile(archive) as package:
        size = 0
        names = set()
        for item in package.infolist():
            name = PurePosixPath(item.filename)
            size += item.file_size
            if (name.is_absolute() or ".." in name.parts or "\\" in item.filename
                    or item.filename in names or (item.external_attr >> 16) & 0o170000 == 0o120000
                    or size > 150_000_000):
                raise ValueError("Ketcher 安装包包含无效路径或超出预期大小。")
            names.add(item.filename)
        package.extractall(destination)


def ensure_runtime(path=None):
    path = Path(path or cache_path())
    if verified(path):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ketcher-install-", dir=path.parent) as folder:
        work = Path(folder)
        archive = work / "standalone.zip"
        _download(ARCHIVE_URL, archive, 20_000_000)
        target = work / "ready"
        unpack(archive, target)
        for name in ("LICENSE", "NOTICE"):
            _download(f"https://raw.githubusercontent.com/epam/ketcher/v{VERSION}/{name}",
                      target / name, 100_000)
        files = {f.relative_to(target).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                 for f in target.rglob("*") if f.is_file()}
        receipt = {"version": VERSION, "source": SOURCE, "archive_sha256": ARCHIVE_SHA256, "files": files}
        (target / "ae-package.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        if not verified(target):
            raise ValueError("Ketcher 安装不完整，未启动编辑器。")
        if path.exists():
            if verified(path):
                return path
            # Keep a corrupt installation for inspection. Never touch drawings.
            backup = Path(tempfile.mkdtemp(prefix="ketcher-incomplete-", dir=path.parent))
            path.rename(backup / "installation")
        try:
            target.rename(path)
        except FileExistsError:
            if not verified(path):
                raise
    return path
