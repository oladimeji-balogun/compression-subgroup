"""Shared image-hashing helpers (PROJECT_PLAN D7/D15).

"Byte-identical" is defined as an identical SHA-256 over the raw file bytes. The
metadata loader (duplicate co-location, D15) and the prepare-data gate report both
use these helpers so there is exactly ONE definition of a duplicate.
"""

from __future__ import annotations

from collections.abc import Iterable
from collections import defaultdict
import hashlib


def hash_file(path: str, chunk_size: int = 1 << 20) -> str | None:
    """Return the streamed SHA-256 hex digest of a file's raw bytes.

    Args:
        path: Filesystem path to the image.
        chunk_size: Read-buffer size in bytes.

    Returns:
        The hex digest, or ``None`` if the file cannot be read.
    """
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(chunk_size), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def hash_paths(
    image_ids: Iterable[str], paths: Iterable[str]
) -> tuple[dict[str, str], int]:
    """Hash many images, returning a per-image digest map and an unreadable count.

    Args:
        image_ids: Image ids, aligned one-to-one with ``paths``.
        paths: Filesystem paths to hash.

    Returns:
        ``(digests, n_unreadable)`` where ``digests`` maps ``image_id -> hex digest``
        for every readable file (unreadable files are omitted).
    """
    digests: dict[str, str] = {}
    n_unreadable = 0
    for image_id, path in zip(image_ids, paths):
        digest = hash_file(path)
        if digest is None:
            n_unreadable += 1
            continue
        digests[str(image_id)] = digest
    return digests, n_unreadable


def duplicate_groups(digests: dict[str, str]) -> list[list[str]]:
    """Group image ids that share a hash into byte-identical duplicate sets.

    Args:
        digests: Mapping of ``image_id -> hex digest`` (e.g. from :func:`hash_paths`).

    Returns:
        A list of image-id groups, each of size >= 2, for every hash shared by more
        than one image. Groups and their members are sorted for determinism.
    """
    by_hash: dict[str, list[str]] = defaultdict(list)
    for image_id, digest in digests.items():
        by_hash[digest].append(image_id)
    groups = [sorted(ids) for ids in by_hash.values() if len(ids) > 1]
    groups.sort()
    return groups
