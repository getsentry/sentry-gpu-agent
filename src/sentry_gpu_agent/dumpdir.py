"""The dump directory: file names, sidecars, and the claim protocol shared with sentry-python.

Whoever renames ``X`` to ``X.uploading`` uploads it; ``X.sent`` marks a dump that is done but kept.
"""

from __future__ import annotations

import contextlib
import os
import re
import stat
from typing import Any, Iterator, Optional

DUMP_SUFFIXES = (".nvcudmp.gz", ".nvcudmp")
CLAIM_SUFFIX = ".uploading"
SENT_SUFFIX = ".sent"
# ``<host>.<pid>.<start>-<random>``: these names are unique, and sentry-python makes the event id from them.
SDK_DUMP_NAME = re.compile(r"\.[0-9]+\.[0-9]+-[0-9a-f]{6}\.nvcudmp(\.gz)?$")


def as_pid(value: Any) -> Optional[int]:
    """``value`` as a pid: a positive int, or a string of ASCII digits. Anything else is None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        if not re.fullmatch(r"[0-9]{1,10}", value):
            return None
        value = int(value)
    return value if isinstance(value, int) and 0 < value < 2**31 else None


@contextlib.contextmanager
def _opened_dir(path: str) -> Iterator[int]:
    """The directory of ``path``, opened: its owner could swap it for a link to someone else's."""
    fd = os.open(os.path.dirname(path), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        yield fd
    finally:
        os.close(fd)


def open_file(path: str, flags: int) -> int:
    with _opened_dir(path) as d:
        return os.open(os.path.basename(path), flags | os.O_NOFOLLOW | os.O_CLOEXEC, 0o666, dir_fd=d)


def rename(src: str, dst: str) -> None:
    with _opened_dir(src) as d:
        os.rename(os.path.basename(src), os.path.basename(dst), src_dir_fd=d, dst_dir_fd=d)


def unlink(path: str) -> None:
    with _opened_dir(path) as d:
        os.unlink(os.path.basename(path), dir_fd=d)


def listing(directory: str, subdirectories: bool) -> list[tuple[str, str]]:
    """``(directory, name)`` of every file, also one level down (in Kubernetes, one directory per pod)."""
    directory = os.path.realpath(directory)  # an admin may link it to another disk
    dirs = [directory]
    if subdirectories:
        try:
            with os.scandir(directory) as it:
                dirs += sorted(e.path for e in it if not e.name.startswith(".") and
                               e.is_dir(follow_symlinks=False))
        except OSError:
            pass
    out = []
    for d in dirs:
        try:
            out += [(d, n) for n in sorted(os.listdir(d))]
        except OSError:
            continue
    return out


def strip_dump_suffix(name: str) -> str:
    for s in DUMP_SUFFIXES:
        if name.endswith(s):
            return name[: -len(s)]
    return name


def pid_from_dump_name(name: str) -> Optional[int]:
    """The pid in a dump's file name, for when no sidecar gives one.

    Only whole dot-separated fields count, because hosts have digits too (``trainer-0``):
    ``<host>.<pid>.<start>-<random>`` (sentry-python), ``[<host>.]<pid>.<time>``,
    ``[<host>.]<pid>``, ``dump_<pid>`` (sentry-native).
    """
    fields = strip_dump_suffix(os.path.basename(name)).split(".")
    last = fields[-1]
    is_time = re.fullmatch(r"[0-9]+", last) and int(last) > 10**9
    if len(fields) >= 2 and (is_time or re.fullmatch(r"[0-9]+-[0-9A-Za-z]+", last)):
        return as_pid(fields[-2])
    m = re.fullmatch(r"(?:dump_)?([0-9]+)", last)
    return as_pid(m.group(1)) if m else None


def sidecar_path_for(dump_path: str, owner: int) -> Optional[str]:
    """``x.nvcudmp.json``, ``x.nvcudmp.gz.json`` or ``x.json``: the first one that the dump's owner wrote."""
    stem = strip_dump_suffix(dump_path)
    for cand in (dump_path + ".json", stem + ".nvcudmp.json", stem + ".json"):
        try:
            st = os.lstat(cand)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) and st.st_uid == owner:
            return cand
    return None


def dump_paths_for(sidecar_path: str) -> list[str]:
    """The dumps a sidecar may belong to: the driver adds ``.gz`` when it compresses."""
    stem = strip_dump_suffix(sidecar_path.removesuffix(".json"))
    return [stem + s for s in DUMP_SUFFIXES]


def claimed_or_sent(dump_path: str) -> bool:
    # lexists: a planted dangling symlink counts too.
    return any(os.path.lexists(dump_path + s) for s in (CLAIM_SUFFIX, SENT_SUFFIX))
