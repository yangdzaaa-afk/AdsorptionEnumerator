"""Build-time preparation of pinned source archives and one missing model.

Run only on the release builder. The application never calls this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


PACKAGES = {"CatKit": "0.5.4", "asap3": "3.13.11", "dftd3": "1.7.0", "acat": "2.0.3"}
MPA_URL = "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mpa_0/mace-mpa-0-medium.model"
MPA_SHA256 = "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638"


def fetch(url, target, expected=None):
    if not target.exists():
        partial = target.with_name(target.name + ".partial")
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3", "--retry-all-errors",
                        "--connect-timeout", "15", "--max-time", "180", "--output", str(partial), url], check=True)
        if expected:
            with partial.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Downloaded artifact hash mismatch: {partial}")
        partial.replace(target)
    with target.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected and actual != expected:
        raise ValueError(f"Downloaded artifact hash mismatch: {target}")
    return {"file": target.name, "source": url, "sha256": actual}


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    sources = directory / "sources"
    sources.mkdir(exist_ok=True)
    receipt = []
    for name, version in PACKAGES.items():
        metadata_path = directory / f"{name}-{version}.json"
        fetch(f"https://pypi.org/pypi/{name}/{version}/json", metadata_path)
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
        artifact, = [row for row in data["urls"] if row["packagetype"] == "sdist"]
        receipt.append(fetch(artifact["url"], sources / artifact["filename"], artifact["digests"]["sha256"]))
    for name, url in {
        "mace-foundations-LICENSE": "https://raw.githubusercontent.com/ACEsuit/mace-foundations/main/LICENSE",
        "mace-foundations-README.md": "https://raw.githubusercontent.com/ACEsuit/mace-foundations/main/README.md",
        "mace-mh-1-CARD.md": "https://huggingface.co/mace-foundations/mace-mh-1/raw/main/README.md",
    }.items():
        receipt.append(fetch(url, sources / name))
    receipt.append(fetch(MPA_URL, directory / "mace-mpa-0-medium.model", MPA_SHA256))
    (sources / "sources.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Pinned release sources prepared in {sources}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory)
