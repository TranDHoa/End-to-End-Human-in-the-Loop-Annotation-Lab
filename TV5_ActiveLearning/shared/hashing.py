"""Image hashing, byte-compatible with TV1 (``scripts/common.py``).

TV5 does not invent its own hashes: the manifest it reads was produced by
TV1's ``scripts/03_check_leakage_and_stats.py``, and TV1 verifies those
hashes when a round is released. If the two implementations disagreed, the
hand-off would fail on the very last step.

The formulas below are a faithful re-implementation of TV1's:

``md5``        md5 of the raw file bytes.
``pixel_md5``  md5 of ``"{w}x{h}:RGB:"`` + the decoded RGB pixel bytes.
               It survives re-encoding, so it detects a *visually identical*
               image stored in a different file.
``phash``      64-bit DCT perceptual hash: grayscale, resized to 32x32,
               8x8 DCT-II, DC coefficient excluded from the median, and the
               64 bits above the median form the hash.

Keeping the implementation here (instead of importing TV1's script) makes
TV5 self-contained, but the test suite pins the two against each other.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

__all__ = ["file_md5", "pixel_md5", "perceptual_hash", "image_hashes", "group_id"]


def _dct_basis() -> np.ndarray:
    """The 8x8 DCT-II basis used by the perceptual hash."""
    x = np.arange(32, dtype=np.float64)
    k = x[:, None]
    basis = np.cos(np.pi * (2 * x + 1) * k / 64) * np.sqrt(2 / 32)
    basis[0, :] /= np.sqrt(2)
    return basis[:8, :]


_DCT = _dct_basis()


def file_md5(path: str | Path) -> str:
    """md5 of the file bytes."""
    digest = hashlib.md5(usedforsecurity=False)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pixel_md5(rgb: Image.Image) -> str:
    """md5 of the decoded pixels, independent of the file encoding."""
    digest = hashlib.md5(usedforsecurity=False)
    digest.update(f"{rgb.width}x{rgb.height}:RGB:".encode())
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def perceptual_hash(rgb: Image.Image) -> str:
    """64-bit DCT perceptual hash, identical to TV1's implementation."""
    array = np.asarray(
        rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64
    )
    coeff = (_DCT @ array @ _DCT.T).ravel()
    # Suppress negligible floating-point noise for flat images.
    coeff = np.round(coeff, 8)
    median = float(np.median(coeff[1:]))
    value = 0
    for bit in coeff > median:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def image_hashes(path: str | Path) -> dict[str, Any]:
    """All hashes TV1 records for one image."""
    with Image.open(path) as image:
        image.load()
        rgb = image.convert("RGB")
        return {
            "md5": file_md5(path),
            "pixel_md5": pixel_md5(rgb),
            "phash": perceptual_hash(rgb),
            "width": rgb.width,
            "height": rgb.height,
        }


def group_id(image_ids: list[str]) -> str:
    """The id of a leakage group: sha256 over the sorted member names."""
    payload = "\n".join(sorted(image_ids))
    return hashlib.sha256(payload.encode()).hexdigest()[:24]
