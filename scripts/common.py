"""Shared deterministic I/O, hashing, taxonomy, and group utilities."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, TypeVar

import numpy as np
from PIL import Image
from tqdm import tqdm

SPLITS = ("train_seed", "val", "test", "pool")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
T = TypeVar("T")
R = TypeVar("R")


def workers_default() -> int:
    return min(16, max(2, os.cpu_count() or 2))


def parallel(fn: Callable[[T], R], items: Iterable[T], workers: int,
             total: int, desc: str) -> Iterator[R]:
    """Bound outstanding futures, preserve input order and reproducibility."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    from itertools import islice
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as executor, tqdm(total=total, desc=desc) as bar:
        while batch := list(islice(iterator, workers * 8)):
            for result in executor.map(fn, batch):
                bar.update(1)
                yield result


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def write_json(path: Path, obj: Any) -> None:
    atomic_text(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def file_md5(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _dct_basis() -> np.ndarray:
    x = np.arange(32, dtype=np.float64)
    k = x[:, None]
    basis = np.cos(np.pi * (2 * x + 1) * k / 64) * np.sqrt(2 / 32)
    basis[0, :] /= np.sqrt(2)
    return basis[:8, :]


_DCT = _dct_basis()


def perceptual_hash(image: Image.Image) -> str:
    """64-bit DCT pHash, fixed 32x32 input; DC excluded from median."""
    array = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    coeff = (_DCT @ array @ _DCT.T).ravel()
    # Suppress negligible floating-point noise for flat images.
    coeff = np.round(coeff, 8)
    median = float(np.median(coeff[1:]))
    value = 0
    for bit in coeff > median:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def image_hashes(path: Path) -> dict[str, Any]:
    with Image.open(path) as image:
        image.load()
        rgb = image.convert("RGB")
        pixel = hashlib.md5(usedforsecurity=False)
        pixel.update(f"{rgb.width}x{rgb.height}:RGB:".encode())
        pixel.update(rgb.tobytes())
        return {"md5": file_md5(path), "pixel_md5": pixel.hexdigest(),
                "phash": perceptual_hash(rgb), "width": rgb.width, "height": rgb.height}


def taxonomy(path: Path, require_confirmed: bool = True) -> tuple[list[str], dict[str, int], str]:
    config = read_json(path)
    if require_confirmed and config.get("status") != "CONFIRMED":
        raise ValueError("Confirm exactly six classes in config/classes.json; set status=CONFIRMED.")
    entries = config["classes"]
    if not isinstance(entries, list) or len(entries) != 6:
        raise ValueError("Exactly six classes required")
    names: list[str] = []
    aliases: dict[str, int] = {}
    for i, item in enumerate(entries):
        name = item["name"].strip()
        if not name or name.casefold() in [x.casefold() for x in names]:
            raise ValueError("Empty or duplicate class name")
        names.append(name)
        if not isinstance(item["aliases"], list) or not item["aliases"]:
            raise ValueError(f"Missing aliases: {name}")
        for alias in [name, *item["aliases"]]:
            key = alias.strip().casefold()
            if not key or (key in aliases and aliases[key] != i):
                raise ValueError(f"Ambiguous alias: {alias}")
            aliases[key] = i
    return names, aliases, file_sha256(path)


def validate_yolo(path: Path, num_classes: int = 6) -> list[int]:
    """Empty file = explicitly reviewed negative; missing file is an error."""
    counts = [0] * num_classes
    seen: set[tuple[int, float, float, float, float]] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        cols = line.split()
        if len(cols) != 5:
            raise ValueError(f"{path}:{number}: expected class x_center y_center width height")
        try:
            cls = int(cols[0])
            x, y, w, h = (float(v) for v in cols[1:])
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: invalid number") from exc
        eps = 2e-6  # tolerance for decimal serialization, not a clipping policy
        if not (0 <= cls < num_classes and all(math.isfinite(v) for v in (x, y, w, h))
                and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
                and x - w / 2 >= -eps and y - h / 2 >= -eps
                and x + w / 2 <= 1 + eps and y + h / 2 <= 1 + eps):
            raise ValueError(f"{path}:{number}: invalid YOLO class/bounds")
        box = (cls, x, y, w, h)
        if box in seen:
            raise ValueError(f"{path}:{number}: duplicate box")
        seen.add(box)
        counts[cls] += 1
    return counts


def copy_file(src: Path, dst: Path, mode: str = "copy") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    elif mode == "copy":
        shutil.copyfile(src, dst)
    else:
        raise ValueError(f"Unknown copy mode: {mode}")


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, i: int) -> int:
        while i != self.parent[i]:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def leakage_groups(rows: list[dict[str, Any]], threshold: int, progress: bool = True) -> list[list[int]]:
    """Connected components of exact/hash/sequence and pHash-distance edges.

    Multi-index: split 64 bits into r+1 disjoint blocks. Any pair with Hamming
    distance <= r shares at least one block. Check candidates exactly (no LSH
    false negatives within this defined hash criterion). Worst case quadratic.
    """
    if not 0 <= threshold <= 8:
        raise ValueError("pHash threshold must be 0..8")
    uf = UnionFind(len(rows))
    for field in ("md5", "pixel_md5", "source_md5", "sequence_id", "image_id"):
        index: dict[str, int] = {}
        for i, row in enumerate(rows):
            value = str(row.get(field, "") or "").casefold()
            if not value:
                continue
            if value in index:
                uf.union(i, index[value])
            else:
                index[value] = i
    nblocks = threshold + 1
    blocks = [(64 * b // nblocks, 64 * (b + 1) // nblocks - 64 * b // nblocks)
              for b in range(nblocks)]
    buckets: list[dict[int, list[int]]] = [{} for _ in blocks]
    hashes: dict[int, int] = {}
    iterable = tqdm(enumerate(rows), total=len(rows), desc="pHash groups", disable=not progress)
    for i, row in iterable:
        h = int(row["phash"], 16)
        if h in hashes:
            uf.union(i, hashes[h])
            continue
        keys = [(h >> start) & ((1 << length) - 1) for start, length in blocks]
        candidates: set[int] = set()
        for bucket, key in zip(buckets, keys):
            candidates.update(bucket.get(key, []))
        for other in candidates:
            j = hashes[other]
            if uf.find(i) != uf.find(j) and (h ^ other).bit_count() <= threshold:
                uf.union(i, j)
        for bucket, key in zip(buckets, keys):
            bucket.setdefault(key, []).append(h)
        hashes[h] = i
    groups: dict[int, list[int]] = {}
    for i in range(len(rows)):
        groups.setdefault(uf.find(i), []).append(i)
    return sorted(groups.values(), key=lambda indices: indices[0])


def group_id(rows: list[dict[str, Any]], indices: list[int]) -> str:
    payload = "\n".join(sorted(rows[i]["image_id"] for i in indices))
    return hashlib.sha256(payload.encode()).hexdigest()[:24]
