"""Join Xids, dump sidecars and dumps of the same failure.

A process never learns its own Xid, so the Xid event and the SDK's events are separate. A match is
by pid **and** GPU: in Kubernetes many pods run as pid 1. Failing that, it is by GPU and time, and
only when there is a single candidate. The pids compared are all the process has (``NSpid``): the
kernel log names the host pid, an SDK in a container its in-container pid.

:mod:`lookup` does the same against Sentry's API.
"""

from __future__ import annotations

import collections
import dataclasses
import logging
import os
import threading
import time
from typing import Any, Callable, Iterable, Optional

from .dumpdir import claimed_or_sent, dump_paths_for, listing, pid_from_dump_name
from .sidecar import (armed_at, load_sidecar, sidecar_gpu_uuid, sidecar_job_tags, sidecar_option, sidecar_pid,
                      sidecar_trace_id, user_name)
from .xid import XidEvent

log = logging.getLogger(__name__)

# A process seen alive (or writing its dump) this close before an Xid may have caused it.
EXIT_GRACE_SECONDS = 5.0
# /proc gives start times to the second, against a boot time that clock corrections move.
START_TIME_SLACK_SECONDS = 2.0
SIDECAR_MAX_AGE_SECONDS = 7 * 24 * 3600
RECENT_XID_SECONDS = 3600


@dataclasses.dataclass
class Match:
    """What a join found, and how: ``"pid"``, ``"time"``, or ``"ambiguous"`` (nothing is picked).

    ``fields`` is what the event borrows from the match; ``candidates`` is what could have matched.
    """

    how: str
    candidates: list[dict]
    fields: dict = dataclasses.field(default_factory=dict)


def compose(matches: Iterable[Optional[Match]]) -> dict:
    """One join out of several. Earlier matches win, except that tags of later ones do.

    A pid match is always used. A match by time is used only when nothing was ambiguous.
    """
    parts = [m for m in matches if m is not None]
    ambiguous = any(m.how == "ambiguous" for m in parts)
    used = [m for m in parts if m.how == "pid" or not ambiguous]
    join: dict[str, Any] = {}
    tags: dict[str, str] = {}
    for m in used:
        tags |= m.fields.get("tags") or {}
        join = m.fields | join
    if any(m.how == "time" for m in used):
        tags["cuda.join"] = "time"
    elif parts:
        tags["cuda.join"] = "pid" if used else "ambiguous"
    if tags:
        join["tags"] = tags
    if ambiguous:
        join["cuda_join"] = {"result": "ambiguous",
                             "candidates": [c for m in parts if m.how != "pid" for c in m.candidates]}
    return join


# --- Xid -> sidecar --------------------------------------------------------------------------------


def _sidecar_fields(path: str, side: dict) -> dict:
    """What an Xid event borrows from a sidecar."""
    user = user_name(side.get("user"))
    fields = {"trace_id": sidecar_trace_id(side), "user": user, "release": sidecar_option(side, "release"),
              "tags": sidecar_job_tags(side), "dump": {"sidecar": path}}
    return {k: v for k, v in fields.items() if v}


def _process_key(path: str, side: dict) -> tuple:
    """Which process a sidecar belongs to: its directory (one per pod), host and pid."""
    name = os.path.basename(path)
    host, sep, _ = name.partition(f".{side['pid']}.")
    return os.path.dirname(path), host if sep else name, side["pid"]


def _pick(sides: list[tuple[str, dict]], how: str) -> Optional[Match]:
    """The one process's newest sidecar; ambiguous when there are several processes."""
    newest: dict[tuple, tuple[str, dict]] = {}
    for path, side in sorted(sides, key=lambda ps: armed_at(*ps)):
        newest[_process_key(path, side)] = (path, side)
    found = sorted(newest.values(), key=lambda ps: armed_at(*ps))
    if not found:
        return None
    candidates = [{"source": "sidecar", "sidecar": p, "pid": s["pid"], "armed_at": armed_at(p, s)} for p, s in found]
    if len(found) > 1:
        return Match("ambiguous", candidates)
    return Match(how, candidates, _sidecar_fields(*found[0]))


class SidecarIndex:
    """Match Xids to the sidecars in the dump directory."""

    def __init__(self, directory: str, subdirectories: bool = True):
        self.directory = directory
        self.subdirectories = subdirectories

    def _load_all(self) -> list[tuple[str, dict]]:
        out: list[tuple[str, dict]] = []
        for d, name in listing(self.directory, self.subdirectories):
            path = os.path.join(d, name)
            try:
                if not name.endswith(".json") or time.time() - os.lstat(path).st_mtime > SIDECAR_MAX_AGE_SECONDS:
                    continue
            except OSError:
                continue
            side = load_sidecar(path)
            if side is not None:
                out.append((path, side | {"pid": sidecar_pid(side) or pid_from_dump_name(name[: -len(".json")])}))
        return out

    def find_for_xid(self, ev: XidEvent, pids: set[int], exclusive: bool = False,
                     started: Callable[[int], Optional[float]] = lambda pid: None,
                     last_seen: Callable[[int], Optional[float]] = lambda pid: None,
                     process_started: Optional[float] = None) -> Optional[Match]:
        """The sidecar of the Xid's process: by pid and GPU, else the only live one on the GPU.

        ``pids`` and ``exclusive`` are :func:`procinfo.pid_aliases`. ``started`` says when a running
        pid started (None: not running), ``last_seen`` when NVML last saw it on the GPU.
        ``process_started`` is when the Xid's own process started, if known: a sidecar armed before
        that was left behind by an earlier process with the same pid.
        """
        sides = [(p, s) for p, s in self._load_all() if ev.gpu_uuid and sidecar_gpu_uuid(s) == ev.gpu_uuid
                 and armed_at(p, s) <= ev.timestamp + 1]
        exact = [(p, s) for p, s in sides if s["pid"] in pids and not _armed_before(p, s, process_started)]
        if exact:
            return _pick(exact, "pid")
        return _pick([(p, s) for p, s in sides if not (exclusive and s["pid"] is not None)
                      and _could_have_caused(p, s, ev, started, last_seen)], "time")


def _armed_before(path: str, side: dict, process_started: Optional[float]) -> bool:
    return process_started is not None and armed_at(path, side) < process_started - START_TIME_SLACK_SECONDS


def _could_have_caused(path: str, side: dict, ev: XidEvent, started: Callable[[int], Optional[float]],
                       last_seen: Callable[[int], Optional[float]]) -> bool:
    """Whether the sidecar's process ran until (nearly) the Xid, and hasn't reported a dump yet."""
    dumps, pid = dump_paths_for(path), side["pid"]
    if pid is None or any(claimed_or_sent(d) for d in dumps):
        return False
    start = started(pid)
    if start is not None:
        return not _armed_before(path, side, start)
    ended = [last_seen(pid) or 0.0]
    for dump in dumps:
        try:
            ended.append(os.lstat(dump).st_mtime)
        except (OSError, ValueError):
            pass
    return max(ended) >= ev.timestamp - EXIT_GRACE_SECONDS


# --- dump -> Xid -----------------------------------------------------------------------------------


class RecentXids:
    """The Xids seen in the last hour, so a dump that finishes later can find its Xid."""

    def __init__(self, maxlen: int = 1000):
        self._items: collections.deque[tuple[XidEvent, Optional[str], set[int]]] = collections.deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def add(self, ev: XidEvent, event_id: Optional[str], pids: Iterable[int] = ()) -> None:
        """``event_id``: None when no event was sent. ``pids``: every pid of the Xid's process, if known."""
        with self._lock:
            self._items.append((ev, event_id, set(pids) | ({ev.pid} if ev.pid is not None else set())))

    def find(self, pid: Optional[int], gpu_uuid: Optional[str], start: float, end: float,
             window: float) -> Optional[Match]:
        """The Xid of a dump: the same pid and GPU, else the only one on the GPU between
        ``start - window`` and ``end``.

        Xids of one pid are one candidate; a follow-on (45) counts only when there is nothing else.
        """
        now = time.time()
        with self._lock:
            items = [it for it in self._items
                     if gpu_uuid and it[0].gpu_uuid == gpu_uuid and now - it[0].timestamp <= RECENT_XID_SECONDS]
        for ev, event_id, pids in reversed(items):
            if pid is not None and pid in pids:
                return Match("pid", [], _xid_fields(ev, event_id))
        cands = [(ev, event_id) for ev, event_id, _ in items if start - window <= ev.timestamp <= end + 1]
        cands = [c for c in cands if c[0].category != "follow_on"] or cands
        if not cands:
            return None
        if len({ev.pid if ev.pid is not None else f"xid {id(ev)}" for ev, _ in cands}) > 1:
            return Match("ambiguous", [
                {"source": "xid", "event_id": event_id, "xid": ev.xid, "pid": ev.pid, "timestamp": ev.timestamp}
                for ev, event_id in sorted(cands, key=lambda c: c[0].timestamp)])
        return Match("time", [], _xid_fields(*min(cands, key=lambda c: abs(c[0].timestamp - start))))


def _xid_fields(ev: XidEvent, event_id: Optional[str]) -> dict:
    out: dict[str, Any] = {"xid": ev.xid, "name": ev.name, "source": ev.source}
    if event_id:
        out["event_id"] = event_id
    for attr in ("fault_address", "fault_type", "access_type", "pid"):
        if getattr(ev, attr) is not None:
            out[attr] = getattr(ev, attr)
    return out
