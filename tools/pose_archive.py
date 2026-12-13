"""Read the frozen single-CO PBE cohort for the native pose experiment.

Klumpers, Hensen & Filot, DFT Dataset of CO Adsorption on Transition-Metal
Surfaces for Neural-Network Potential Training, https://doi.org/10.5281/zenodo.18944140.
Only reads the local v1 archive. No data download, extraction or model inference.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from ase.io import read
import numpy as np


ARCHIVE_MD5 = "8fb4b975060dea2669433cc3348f088f"
COHORT_SHA256 = "061a49fdd6ac69ee48e849c56809a3f3097945184490c99de7ae323b23bfc67e"


@dataclass
class Pair:
    source: str
    digest: str
    metal: str
    cell: np.ndarray
    initial: np.ndarray
    last: np.ndarray


def _pair(source: str, digest: str, raw: bytes, directory: str) -> Pair | str:
    """Return a pair or the first applicable exclusion in the reviewed order."""
    _, facet, sample, _, _ = source.split("/")
    metal = sample.split("_")[1]
    # Post-hoc exclusion in the prior review, docs/SEARCH_DEPTH_20261212.zh-CN.md.
    if facet == "A3" and metal == "Ag":
        return "previously_flagged_A3_Ag"
    nframes = raw.count(b"TOTAL-FORCE")
    if nframes < 2:
        return "too_few_frames"
    if b"General timing" not in raw or b"reached required accuracy" not in raw:
        return "no_stop_marker"
    if raw.count(b"aborting loop because EDIFF is reached") != nframes:
        return "electronic_steps_unconfirmed"
    with io.StringIO(raw.decode()) as stream:
        # ASE looks for POSCAR/CONTCAR beside OUTCAR. Never use the caller's
        # files to infer constraints that the archive has not provided.
        stream.name = str(Path(directory) / "OUTCAR")
        frames = read(stream, index=":", format="vasp-out", parallel=False)
    first, last = frames[0], frames[-1]
    expected = [metal] * (len(first) - 2) + ["C", "O"]
    if len(frames) != nframes or not all(
        x.get_chemical_symbols() == expected
        and np.allclose(x.cell.array, first.cell.array, atol=1e-6, rtol=0)
        and np.isfinite(x.positions).all() for x in frames
    ):
        return "invalid_layout"
    if not 0.95 < first.get_distance(-2, -1, mic=True) < 1.45:
        return "invalid_initial_CO"
    return Pair(source, digest, metal, first.cell.array.copy(), first.positions.copy(), last.positions.copy())


def cohort_digest(pairs: list[Pair]) -> str:
    """Verify ordered aliases and parsed coordinates against the reviewed cohort."""
    digest = hashlib.sha256()
    for pair in pairs:
        digest.update(f"{pair.source}\t{pair.digest}\n".encode())
        for a in (pair.cell, pair.initial, pair.last):
            digest.update(np.asarray(a, dtype="<f8").tobytes())
    return digest.hexdigest()


def archive_pairs(path: Path | str) -> list[Pair]:
    """Return first/last frames sorted by the smallest path for each exact duplicate."""
    aliases = {}
    pairs = []
    reasons = Counter()
    with Path(path).open("rb") as file:
        if hashlib.file_digest(file, "md5").hexdigest() != ARCHIVE_MD5:
            raise ValueError("请使用 Zenodo 18944140 v1 的原始 singlets_PBE.tar.gz，MD5 校验失败。")
        file.seek(0)
        with TemporaryDirectory() as directory, tarfile.open(fileobj=file, mode="r|gz", encoding="utf-8") as archive:
            for info in archive:
                if not info.isfile() or not info.name.endswith("/OUTCAR"):
                    continue
                with archive.extractfile(info) as member:
                    raw = member.read()
                digest = hashlib.sha256(raw).hexdigest()
                names = aliases.setdefault(digest, [])
                names.append(info.name)
                if len(names) > 1:
                    continue
                item = _pair(info.name, digest, raw, directory)
                if isinstance(item, str):
                    reasons[item] += 1
                else:
                    pairs.append(item)
    for pair in pairs:
        names = aliases[pair.digest]
        if any(f"_{pair.metal}_CO_" not in name for name in names):
            raise ValueError("重复 OUTCAR 的金属或物种标识冲突。")
        pair.source = min(names)
    pairs.sort(key=lambda p: p.source)
    total = sum(map(len, aliases.values()))
    if len(aliases) != len(pairs) + sum(reasons.values()) or cohort_digest(pairs) != COHORT_SHA256:
        raise ValueError("位姿样本、顺序或坐标与已核验记录不符，请核对源文件与 ASE 解析版本。")
    print("archive", total, "exact_duplicates", total - len(aliases), "unique", len(aliases))
    print("exclusions", sorted(reasons.items()), "paired", len(pairs))
    print("metal", sorted(Counter(p.metal for p in pairs).items()))
    return pairs
