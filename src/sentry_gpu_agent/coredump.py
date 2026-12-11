"""Which Xid a CUDA coredump implies.

The driver often reports no Xid for a process that has dumps armed, so the dump's exception can be
the only trace of it. The format is described in NVIDIA's ``cudacoredump.h``: an ELF file in which each
device's SM table holds the exception of every SM (driver R555 and later).
"""

from __future__ import annotations

import gzip
import heapq
import struct
from typing import BinaryIO, Iterator, Optional, cast

# CUDBGException_t (cudadebugger.h) -> Xid, as measured on R580, R590 and R620. Keep it the same as
# Sentry's _CUDA_EXCEPTION_XID. Left out, as they came with different Xids: an illegal instruction (or its
# encoding), an invalid address space and an out-of-range address.
XID_BY_EXCEPTION = {
    14: 31,  # WARP_ILLEGAL_ADDRESS
    30: 31,  # WARP_MMU_FAULT
    6: 13,  # WARP_MISALIGNED_ADDRESS
    8: 43,  # WARP_INVALID_PC
    24: 43,  # WARP_PC_OVERFLOW
    12: 43,  # WARP_ASSERT
}

_MAGIC = b"\x7fELF\x02\x01\x01\x33"  # ELF64, little-endian, ELFOSABI_CUDA
_EHDR = struct.Struct("<16sHHIQQQIHHHHHH")
_SHDR = struct.Struct("<IIQQQQIIQQ")
_SHT_SM_TABLE = 0x8000000B
_EXCEPTION = struct.Struct("<8xI")  # the start of a CudbgSmTableEntry
# Anyone can write a dump, so nothing in it is trusted.
_MAX_OFFSET = 2 * 1024**3  # what a gzipped dump may inflate to
_MAX_SECTIONS = 4_000_000
_MAX_SM_TABLE = 1024 * 1024
_MAX_SM_TABLES = 64


def implied_xid(f: BinaryIO, gzipped: bool) -> Optional[int]:
    """The Xid that the dump's exceptions imply; None if they imply none, or several."""
    dump = cast(BinaryIO, gzip.GzipFile(fileobj=f)) if gzipped else f
    try:
        dump.seek(0)
        xids = {XID_BY_EXCEPTION[e] for e in _sm_exceptions(dump) if e in XID_BY_EXCEPTION}
    except Exception:  # truncated, not a dump, or hostile: the upload goes on without it
        return None
    return xids.pop() if len(xids) == 1 else None


def _sm_exceptions(f: BinaryIO) -> Iterator[int]:
    tables = ((offset, size, entry) for kind, offset, size, entry in _sections(f) if kind == _SHT_SM_TABLE)
    for offset, size, entry in heapq.nsmallest(_MAX_SM_TABLES, tables):
        if entry < _EXCEPTION.size or size > _MAX_SM_TABLE:
            continue
        f.seek(_checked(offset))
        data = f.read(size)
        for start in range(0, len(data) - entry + 1, entry):
            yield _EXCEPTION.unpack_from(data, start)[0]


def _sections(f: BinaryIO) -> Iterator[tuple[int, int, int, int]]:
    """``(type, offset, size, entry size)`` of each section."""
    header = _EHDR.unpack(f.read(_EHDR.size))
    ident, sections_at, entry, count = header[0], header[6], header[11], header[12]
    if not ident.startswith(_MAGIC) or entry != _SHDR.size:
        return
    f.seek(_checked(sections_at))
    read = 0
    while not count or read < count:
        data = f.read(_SHDR.size)
        if len(data) < _SHDR.size:
            return
        section = _SHDR.unpack(data)
        if not count:  # 65280 sections or more: the first one's size is the count
            count = min(section[5], _MAX_SECTIONS) or 1
        read += 1
        yield section[1], section[4], section[5], section[9]


def _checked(offset: int) -> int:
    if offset > _MAX_OFFSET:
        raise ValueError("offset out of range")
    return offset
