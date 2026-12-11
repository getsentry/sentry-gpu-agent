"""Parse ``NVRM: Xid`` lines from the kernel log and group the lines of one Xid into one event.

Accepted line shapes (anything before ``NVRM:`` is a prefix we only mine for a timestamp):

- ``/dev/kmsg`` records: ``4,1234,5678901234,-;NVRM: Xid (PCI:0000:3b:00): 31, pid=…``
- ``dmesg``: ``[  123.456789] NVRM: Xid …``; ``dmesg -T``: ``[Tue Dec  1 12:00:00 2026] NVRM: …``
- syslog/journal: ``Dec 01 12:00:00 node kernel: NVRM: Xid …``

One Xid often logs several lines: Xid 13 prints the SM warp exception, the ESR registers and the
global exception as separate ``Xid (…): 13`` lines. The :class:`Assembler` folds lines with the same
GPU and Xid number that arrive within ``window`` seconds into one :class:`XidEvent`.
"""

from __future__ import annotations

import calendar
import errno
import os
import re
import select
import sys
import time
from datetime import datetime
from typing import Callable, Iterable, Iterator, Optional, TextIO

from .xid import XidEvent, normalize_pci

_XID_RE = re.compile(
    r"NVRM: Xid \((?:PCI:)?(?P<pci>[0-9A-Fa-f:.]+)\):\s*(?P<xid>\d+),\s*(?P<rest>.*)$"
)
_GPU_AT_RE = re.compile(
    r"NVRM: GPU at (?:PCI:)?(?P<pci>[0-9A-Fa-f:.]+): (?P<uuid>GPU-[0-9A-Fa-f-]+)"
)
_PID_RE = re.compile(r"^pid=(?P<pid>'?<unknown>'?|\d+),\s*(?:name=(?P<name>.*?)(?:,\s*|$))?")
_FAULT_ADDR_RE = re.compile(r"faulted @ (?P<addr>0x[0-9A-Fa-f_]+)")
_FAULT_TYPE_RE = re.compile(r"Fault is of type (?P<type>\S+)(?: (?P<access>[A-Z_]+))?")
_ENGINE_RE = re.compile(r"MMU Fault: ENGINE (?P<engine>.+?) faulted @")
# The driver prints this when it couldn't read the fault (dumps armed): the address is wrong then.
_NO_ADDRESS_RE = re.compile(r"(UNRECOGNIZED_CLIENT) faulted @ 0x[0-9A-Fa-f_]+")
_CHANNEL_RE = re.compile(r"\b(?:Ch|ChID|[Cc]hannel) (?:0x)?(?P<ch>[0-9A-Fa-f]{4,})\b")
_CONTINUATION_RE = re.compile(r"MMU Fault:|Fault is of type")
_DMESG_TS_RE = re.compile(r"^\[\s*(?P<ts>\d+\.\d+)\]")
_KMSG_RE = re.compile(r"^\d+,\d+,(?P<usec>\d+),[^;]*;")
_ISO_RE = re.compile(r"(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)")
_DMESG_T_RE = re.compile(r"^\[(?P<ts>\w{3} \w{3} [ \d]\d \d{2}:\d{2}:\d{2} \d{4})\]")
_SYSLOG_RE = re.compile(r"^(?P<ts>\w{3} [ \d]\d \d{2}:\d{2}:\d{2}) ")


def prefix_time(prefix: str) -> Optional[float]:
    """The time a recorded line's prefix carries, in seconds on some clock; ``None`` if none.

    Used only to order and group recorded lines in :func:`parse_lines`; the clocks differ by
    format (seconds since boot for ``dmesg``, epoch for the others, year 1900 for syslog).
    """
    prefix = prefix.lstrip("> ")
    m = _DMESG_TS_RE.match(prefix)
    if m:
        return float(m.group("ts"))
    m = _DMESG_T_RE.match(prefix)
    if m:
        try:
            return calendar.timegm(time.strptime(" ".join(m.group("ts").split()), "%a %b %d %H:%M:%S %Y"))
        except ValueError:
            return None
    m = _ISO_RE.search(prefix)
    if m:
        try:
            return datetime.fromisoformat(m.group("ts").replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    m = _SYSLOG_RE.match(prefix)
    if m:
        try:
            # No year in syslog stamps; Python 3.15 refuses to parse a date without one.
            return calendar.timegm(time.strptime("2000 " + " ".join(m.group("ts").split()),
                                                 "%Y %b %d %H:%M:%S"))
        except ValueError:  # localized month names
            return None
    return None


def parse_line(line: str, now: Optional[float] = None) -> Optional[XidEvent]:
    """Parse one kernel-log line. Returns an :class:`XidEvent` for an Xid line, else ``None``."""
    m = _XID_RE.search(line)
    if not m:
        return None
    now = time.time() if now is None else now
    # Not the kernel's timestamp: its clock drifts, and stops during suspend.
    ev = XidEvent(xid=int(m.group("xid")), source="kmsg", timestamp=now)
    ev.pci_bus_id = normalize_pci(m.group("pci"))
    ev.raw_lines.append(line.rstrip("\n"))

    prefix = line[: m.start()]
    km = _KMSG_RE.match(prefix)
    if km:
        ev.kernel_time = int(km.group("usec")) / 1e6
    else:
        dm = _DMESG_TS_RE.match(prefix)
        if dm:
            ev.kernel_time = float(dm.group("ts"))

    rest = m.group("rest").strip()
    pm = _PID_RE.match(rest)
    if pm:
        pid = pm.group("pid").strip("'")
        if pid.isdigit():
            ev.pid = int(pid)
            ev.pid_source = "kmsg"
        name = (pm.group("name") or "").strip().strip("'")
        if name and name != "<unknown>":
            ev.process_name = name
        rest = rest[pm.end():].strip()
    ev.message = _NO_ADDRESS_RE.sub(r"\1 faulted", rest)
    _parse_details(ev, rest)
    return ev


def _parse_details(ev: XidEvent, text: str) -> None:
    am = _FAULT_ADDR_RE.search(_NO_ADDRESS_RE.sub("", text))
    if am and ev.fault_address is None:
        ev.fault_address = hex(int(am.group("addr")[2:].replace("_", ""), 16))
    tm = _FAULT_TYPE_RE.search(text)
    if tm and ev.fault_type is None:
        ev.fault_type = tm.group("type")
        ev.access_type = tm.group("access")
    em = _ENGINE_RE.search(text)
    if em and ev.mmu_engine is None:
        ev.mmu_engine = em.group("engine")
    cm = _CHANNEL_RE.search(text)
    if cm and ev.channel is None:
        ev.channel = cm.group("ch").lower()


def parse_gpu_at(line: str) -> Optional[tuple[str, str]]:
    """``NVRM: GPU at PCI:0000:3b:00: GPU-…`` → ``(pci, uuid)``; the driver prints it next to some Xids."""
    m = _GPU_AT_RE.search(line)
    if not m:
        return None
    return normalize_pci(m.group("pci")) or m.group("pci"), m.group("uuid")


class Assembler:
    """Fold the lines of one Xid into one event.

    Lines with the same GPU and Xid number join the open event while they keep arriving within
    ``window`` seconds of the previous line. When the lines name different pids, the pid from a
    line with a channel wins and the others go to ``other_pids``. After ``MAX_LINES`` lines a new
    event starts, so that an Xid that never pauses is still reported.
    """

    MAX_LINES = 50

    def __init__(self, window: float = 1.0):
        self.window = window
        self._open: dict[tuple[Optional[str], int], tuple[XidEvent, float]] = {}
        self.pci_to_uuid: dict[str, str] = {}
        self._pid_from_channel: set[tuple[Optional[str], int]] = set()

    def feed(self, line: str, now: Optional[float] = None) -> list[XidEvent]:
        """Feed one line. Returns events completed by it (a new, different Xid closes nothing)."""
        now = time.time() if now is None else now
        done = self.flush(now)
        gpu = parse_gpu_at(line)
        if gpu:
            self.pci_to_uuid[gpu[0]] = gpu[1]
            for (pci, _), (open_ev, _) in self._open.items():
                if pci == gpu[0] and not open_ev.gpu_uuid:
                    open_ev.gpu_uuid = gpu[1]
            return done
        ev = parse_line(line, now)
        if ev is None:
            # Fault text wrapped onto its own line(s): attach it to the newest open Xid.
            if "NVRM:" not in line and _CONTINUATION_RE.search(line) and self._open:
                key = max(self._open, key=lambda k: self._open[k][1])
                open_ev, _ = self._open[key]
                _parse_details(open_ev, line)
                open_ev.raw_lines.append(line.rstrip("\n"))
                self._open[key] = (open_ev, now)
            return done
        if ev.pci_bus_id in self.pci_to_uuid:
            ev.gpu_uuid = self.pci_to_uuid[ev.pci_bus_id]
        key = (ev.pci_bus_id, ev.xid)
        cur = self._open.get(key)
        if cur is not None and (ev.mmu_engine and cur[0].mmu_engine or ev.fault_address and cur[0].fault_address
                                or len(cur[0].raw_lines) >= self.MAX_LINES):
            # Each MMU fault line is its own fault: start a new event.
            done.append(cur[0])
            del self._open[key]
            cur = None
        if cur is not None:
            open_ev, _ = cur
            if ev.pid is not None and open_ev.pid is not None and ev.pid != open_ev.pid:
                # One Xid can name several pids: the summary lines carry whatever task was
                # current (kubelet in the Xid 95 fixture), the channel line the channel's owner.
                # The owner is the one we want.
                if ev.channel and key not in self._pid_from_channel:
                    open_ev.other_pids.append(open_ev.pid)
                    open_ev.pid, open_ev.process_name = ev.pid, ev.process_name
                    self._pid_from_channel.add(key)
                elif ev.pid not in open_ev.other_pids:
                    open_ev.other_pids.append(ev.pid)
            elif ev.pid is not None and ev.channel:
                self._pid_from_channel.add(key)
            if ev.message and ev.message != open_ev.message:
                open_ev.details.append(ev.message)
            open_ev.raw_lines += ev.raw_lines
            _fill(open_ev, ev)
            self._open[key] = (open_ev, now)
            return done
        if ev.pid is not None and ev.channel:
            self._pid_from_channel.add(key)
        else:
            self._pid_from_channel.discard(key)
        self._open[key] = (ev, now)
        return done

    def flush(self, now: Optional[float] = None, force: bool = False) -> list[XidEvent]:
        """Close and return events whose last line is older than ``window`` (all, with ``force``)."""
        now = time.time() if now is None else now
        done = []
        for key, (ev, last) in list(self._open.items()):
            if force or abs(now - last) > self.window:
                done.append(ev)
                del self._open[key]
        done.sort(key=lambda e: e.timestamp)
        return done


def _fill(dst: XidEvent, src: XidEvent) -> None:
    for attr in ("pid", "process_name", "pid_source", "fault_address", "fault_type", "access_type",
                 "mmu_engine", "channel", "gpu_uuid", "kernel_time"):
        if getattr(dst, attr) is None and getattr(src, attr) is not None:
            setattr(dst, attr, getattr(src, attr))


def parse_lines(lines: Iterable[str], window: float = 1.0) -> list[XidEvent]:
    """Parse a recorded log in one go: consecutive lines of one Xid fold into one event."""
    asm = Assembler(window=window)
    out: list[XidEvent] = []
    t = 0.0
    for line in lines:
        # Use the time in the line's prefix when there is one; otherwise space lines closely so
        # that adjacent lines of one Xid group together.
        i = line.find("NVRM:")
        pt = prefix_time(line[:i]) if i > 0 else None
        t = pt if pt is not None else t + 0.001
        out += asm.feed(line, now=t)
    out += asm.flush(force=True)
    return out


# --- sources -------------------------------------------------------------------------------

IDLE_SECONDS = 0.25  # how often an idle source yields None, so that finished Xids are flushed


def read_kmsg(path: str = "/dev/kmsg", stop: Optional[Callable[[], bool]] = None) -> Iterator[Optional[str]]:
    """Yield ``/dev/kmsg`` records as lines, and ``None`` while idle.

    Starts at the end of the ring, so a restart doesn't resend old Xids.
    """
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        os.lseek(fd, 0, os.SEEK_END)
        while not (stop and stop()):
            r, _, _ = select.select([fd], [], [], IDLE_SECONDS)
            if not r:
                yield None
                continue
            try:
                data = os.read(fd, 8192)
            except BlockingIOError:
                continue
            except OSError as e:
                if e.errno == errno.EPIPE:  # we fell behind and records were overwritten
                    continue
                raise
            # A record is "prio,seq,usec,flags;message\n" with continuation lines starting " ".
            yield data.decode("utf-8", "replace").split("\n", 1)[0]
    finally:
        os.close(fd)


def follow_file(path: str, stop: Optional[Callable[[], bool]] = None) -> Iterator[Optional[str]]:
    """``tail -F`` a log file (kern.log, a journal export); yields ``None`` while idle."""
    f: Optional[TextIO] = None
    inode = None
    from_start = False
    while not (stop and stop()):
        if f is None:
            try:
                f = open(path, "r", errors="replace")
                inode = os.fstat(f.fileno()).st_ino
                if not from_start:
                    f.seek(0, os.SEEK_END)
                from_start = True  # after a rotation, read the new file from its start
            except FileNotFoundError:
                time.sleep(1.0)
                yield None
                continue
        line = f.readline()
        if line:
            yield line
            continue
        try:
            st = os.stat(path)
            if st.st_ino != inode or st.st_size < f.buffer.tell():  # rotated or truncated
                f.close()
                f = None
                continue
        except FileNotFoundError:
            pass
        time.sleep(IDLE_SECONDS)
        yield None
    if f:
        f.close()


def read_stream(stream: TextIO = sys.stdin, stop: Optional[Callable[[], bool]] = None) -> Iterator[Optional[str]]:
    """Read lines from a pipe (``dmesg -w | …``, ``journalctl -kf | …``)."""
    for line in stream:
        if stop and stop():
            return
        yield line
