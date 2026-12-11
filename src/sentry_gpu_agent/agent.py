"""The pipeline: sources, merge window, joins, sends.

The main loop never blocks. Sentry API lookups and sends run on their own threads, so a slow API or
a hanging Relay delays only the Xid it has.
"""

from __future__ import annotations

import collections
import concurrent.futures
import dataclasses
import functools
import logging
import queue
import sys
import threading
import time
from typing import Any, Callable, Iterator, Optional

from . import kmsg, procinfo
from .config import Config
from .dumps import DumpWatcher
from .envelope import KeyRefused, SendError, Transport
from .events import xid_event
from .join import Match, RecentXids, SidecarIndex, compose
from .lookup import LookupFailed, SentryLookup
from .nvml import Inventory, NvmlXidWatcher, ProcessTracker, load_pynvml, read_inventory
from .xid import XidEvent

log = logging.getLogger(__name__)

LOOKUP_WORKERS = 4
SEND_WORKERS = 8
MAX_SEND_ATTEMPTS = 30  # about 50 minutes
MAX_PENDING = 1000
KEY_CHECK_SECONDS = 60
# The kernel log can print Xid 13 lines with no pid for a crash that has one of these Xids.
XIDS_WITH_13 = (31, 43)


@dataclasses.dataclass
class _Pending:
    ev: XidEvent
    merge_until: float
    process: dict = dataclasses.field(default_factory=dict)  # read when the Xid arrives, before it exits
    no_joins: bool = False  # joining it failed: send the plain event
    # the Sentry API join
    lookup: Optional[concurrent.futures.Future] = None  # the one in flight
    lookup_until: float = 0.0
    next_lookup: float = 0.0
    lookups: int = 0  # lookups that got an answer
    api_match: Optional[Match] = None
    # sending
    event: Optional[dict] = None  # built once, so that a retry keeps its event id
    sending: Optional[concurrent.futures.Future] = None
    attempts: int = 0
    next_send: float = 0.0

    @property
    def pids(self) -> tuple[set[int], bool]:
        return procinfo.pid_aliases(self.ev.pid, self.process)


def _may_belong_to_another(ev: XidEvent) -> bool:
    return ev.xid == 13 and ev.source == "kmsg" and ev.pid is None


class Agent:
    def __init__(self, cfg: Config, transport: Any = None, dumps_transport: Any = None,
                 nvml: Any = "auto", proc: str = "/proc", lookup: Optional[SentryLookup] = None):
        self.cfg = cfg
        self.proc = proc
        self.transport = transport or (Transport(cfg.dsn) if cfg.dsn else None)
        if dumps_transport is None and cfg.dumps_dsn:
            dumps_transport = self.transport if cfg.dumps_dsn == cfg.dsn else Transport(cfg.dumps_dsn)
        self.dumps_transport = dumps_transport
        self.nvml = load_pynvml() if nvml == "auto" else nvml
        self.inventory: Optional[Inventory] = None
        self.tracker = ProcessTracker(cfg.nvml.process_memory_seconds)
        self.recent = RecentXids()
        self.sidecars = (SidecarIndex(cfg.dumps.directory, cfg.dumps.scan_subdirectories)
                         if cfg.dumps.enabled else None)
        self.lookup = lookup
        if self.lookup is None and cfg.join.sentry_api:
            token = cfg.auth_token()
            if token:
                self.lookup = SentryLookup(cfg.join.sentry_url, cfg.join.org, token, cfg.join.projects)
            else:
                log.warning("join.sentry_api is on but $%s is empty; API join disabled",
                            cfg.join.auth_token_env)
        self.lookup_executor: concurrent.futures.Executor = concurrent.futures.ThreadPoolExecutor(
            LOOKUP_WORKERS, thread_name_prefix="sentry-lookup")
        self.send_executor: concurrent.futures.Executor = concurrent.futures.ThreadPoolExecutor(
            SEND_WORKERS, thread_name_prefix="xid-send")
        self._q: "queue.Queue[XidEvent]" = queue.Queue()
        self._pending: list[_Pending] = []
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._nvml_watcher: Optional[NvmlXidWatcher] = None
        self._sidecar_transports: dict[str, Transport] = {}
        self._key_checked = False
        self._next_key_check = 0.0
        self.dump_watcher: Optional[DumpWatcher] = None
        self.sent: collections.deque[tuple[XidEvent, str]] = collections.deque(maxlen=1000)

    # --- setup -------------------------------------------------------------------------------

    def init_nvml(self) -> None:
        if self.nvml is None:
            log.info("pynvml not installed: no NVML inventory or Xid events")
            return
        try:
            self.nvml.nvmlInit()
            self.inventory = read_inventory(self.nvml)
        except Exception as e:
            log.warning("NVML unavailable (%s): kernel log only", e)
            self.nvml = None
            return
        log.info("NVML: driver %s, %d GPU(s): %s", self.inventory.driver_version, len(self.inventory.gpus),
                 ", ".join(f"{g.index}:{g.uuid}@{g.pci_bus_id}" for g in self.inventory.gpus))

    @property
    def merge_window(self) -> float:
        srcs = set(self.cfg.xid.sources)
        if "nvml" not in srcs or not srcs & {"kmsg", "file", "stdin"} or self.nvml is None:
            return 0.0
        return self._full_window

    @property
    def _full_window(self) -> float:
        # A kernel-log Xid only gets here once its last line is older than the group window.
        return self.cfg.xid.merge_window_seconds + self.cfg.xid.group_window_seconds + kmsg.IDLE_SECONDS

    def start(self) -> None:
        self.init_nvml()
        srcs = self.cfg.xid.sources
        if "nvml" in srcs and self.nvml is not None and self.inventory and self.inventory.gpus:
            self._nvml_watcher = NvmlXidWatcher(self.nvml, self.inventory, self.submit, self.tracker,
                                                self.cfg.nvml.process_poll_seconds,
                                                alive=lambda pid: procinfo.pid_alive(pid, self.proc))
            try:
                self._nvml_watcher.start()
            except Exception as e:
                log.warning("NVML Xid events unavailable (%s)", e)
                self._nvml_watcher = None
        for name in ("kmsg", "file", "stdin"):
            if name in srcs:
                self._spawn(f"xid-{name}", functools.partial(self._run_log_source, name))
        if self.cfg.dumps.enabled:
            if self.dumps_transport is None:
                log.warning("dumps enabled but no DSN: not watching %s", self.cfg.dumps.directory)
            else:
                self.dump_watcher = DumpWatcher(self.cfg.dumps, self.cfg.node_name, self.cfg.environment,
                                                self.send_dump, self.recent,
                                                self.cfg.join.window_seconds, self.inventory, self.proc,
                                                self.check_dump_key)
                self.dump_watcher.start()

    def send_dump(self, event: dict, attachments: tuple = (), dsn: Optional[str] = None) -> str:
        """Send a dump event: to the sidecar's DSN when it gave one, else to the dumps DSN."""
        return self._dump_transport(dsn).send(event, attachments)

    def check_dump_key(self, dsn: Optional[str]) -> bool:
        return self._dump_transport(dsn).check_key()

    def _dump_transport(self, dsn: Optional[str]) -> Any:
        if not dsn:
            return self.dumps_transport
        transport = self._sidecar_transports.get(dsn)
        if transport is None:
            transport = self._sidecar_transports[dsn] = Transport(dsn)
        return transport

    def _spawn(self, name: str, target: Callable[[], None]) -> None:
        t = threading.Thread(target=target, name=name, daemon=True)
        t.start()
        self._threads.append(t)

    def _run_log_source(self, name: str) -> None:
        stop = self._stop.is_set
        lines: Iterator[Optional[str]]
        try:
            if name == "kmsg":
                lines = kmsg.read_kmsg(self.cfg.xid.kmsg_path, stop=stop)
            elif name == "file":
                lines = kmsg.follow_file(self.cfg.xid.file_path, stop=stop)
            else:
                lines = kmsg.read_stream(sys.stdin, stop=stop)
            self.feed_lines(lines)
        except PermissionError as e:
            log.warning("kernel log source %s not readable (%s); needs CAP_SYSLOG or dmesg_restrict=0. "
                        "Continuing without it.", name, e)
        except FileNotFoundError as e:
            log.warning("kernel log source %s missing (%s); continuing without it", name, e)
        except Exception:
            log.exception("kernel log source %s failed", name)

    def feed_lines(self, lines: Iterator[Optional[str]]) -> None:
        asm = kmsg.Assembler(self.cfg.xid.group_window_seconds)
        for line in lines:
            events = asm.feed(line) if line is not None else asm.flush()
            for ev in events:
                self.submit(ev)
        for ev in asm.flush(force=True):
            self.submit(ev)

    # --- pipeline ----------------------------------------------------------------------------

    def submit(self, ev: XidEvent) -> None:
        """Thread-safe entry point for every source."""
        self._q.put(ev)

    def run_forever(self) -> None:
        while not self._stop.is_set():
            try:
                self.step(timeout=0.2)
            except Exception:
                log.exception("agent step failed")
                self._stop.wait(0.2)
        self.close()

    def step(self, timeout: float = 0.0, now: Optional[float] = None) -> None:
        try:
            ev = self._q.get(timeout=timeout) if timeout else self._q.get_nowait()
            while True:
                try:
                    self._accept(ev, now)
                except Exception:  # send it plain rather than lose it
                    log.exception("Xid %d: cannot look up its details", ev.xid)
                    self._pending.append(_Pending(ev=ev, merge_until=0.0, no_joins=True))
                ev = self._q.get_nowait()
        except queue.Empty:
            pass
        self._tick(now)

    def drain(self, deadline: float = 5.0) -> None:
        """Keep stepping until nothing is pending or ``deadline`` seconds pass."""
        end = time.time() + deadline
        while (self._pending or not self._q.empty()) and time.time() < end:
            self.step(timeout=0.2)
        if self._pending:
            log.warning("%d Xid event(s) still pending at exit, not sent", len(self._pending))

    def _accept(self, ev: XidEvent, now: Optional[float]) -> None:
        now = time.time() if now is None else now
        if self.inventory:
            self.inventory.resolve(ev)
        for p in self._pending:
            if p.ev.xid == ev.xid and p.ev.gpu_key and p.ev.gpu_key == ev.gpu_key \
                    and ev.source not in p.ev.source.split("+") and now <= p.merge_until:
                pid = p.ev.pid
                if ev.source == "kmsg":  # it has the richer text
                    ev.merge_from(p.ev)
                    p.ev = ev
                else:
                    p.ev.merge_from(ev)
                if p.ev.pid is not None and p.ev.pid != pid:
                    p.process = procinfo.process_info(p.ev.pid, self.proc)
                return
        for p in self._pending:
            if p.event is None and self._same_crash(p.ev, ev):
                p.ev.absorb(ev)
                return
        if len(self._pending) >= MAX_PENDING:
            log.error("Xid %d on %s: dropped, %d Xids are already waiting", ev.xid, ev.gpu_key, MAX_PENDING)
            return
        # From when the Xid happened, unless its clock is ahead.
        window = self._full_window if _may_belong_to_another(ev) else self.merge_window
        p = _Pending(ev=ev, merge_until=min(now, ev.timestamp) + window)
        if ev.pid is not None:
            p.process = procinfo.process_info(ev.pid, self.proc)
        for other in [o for o in self._pending if o.event is None and self._same_crash(ev, o.ev)]:
            ev.absorb(other.ev)
            self._pending.remove(other)
        self._pending.append(p)

    def _same_crash(self, ev: XidEvent, xid13: XidEvent) -> bool:
        """Whether ``xid13`` has no process of its own because ``ev`` is the Xid of its crash."""
        return (_may_belong_to_another(xid13) and ev.xid in XIDS_WITH_13
                and ev.gpu_key is not None and ev.gpu_key == xid13.gpu_key
                and abs(ev.timestamp - xid13.timestamp) <= self.cfg.xid.merge_window_seconds
                and (self.cfg.xid.reports(ev.xid) or not self.cfg.xid.reports(xid13.xid))
                and len(ev.raw_lines) < kmsg.Assembler.MAX_LINES)

    def _tick(self, now: Optional[float]) -> None:
        now = time.time() if now is None else now
        keep = []
        for p in self._pending:
            try:
                waiting = self._advance(p, now)
            except Exception:
                # One Xid must not hold up the others, or be lost.
                log.exception("Xid %d: failed%s", p.ev.xid,
                              "; dropped" if p.no_joins else "; sending it without its joins")
                waiting = not p.no_joins
                p.no_joins, p.event = True, None
            if waiting:
                keep.append(p)
        self._pending = keep

    def _advance(self, p: _Pending, now: float) -> bool:
        """Move one Xid on. True while it stays pending."""
        if p.event is None:
            stopping = self._stop.is_set()  # then everything goes out at once, with what it has
            if now < p.merge_until and not stopping:
                return True
            if not self.cfg.xid.reports(p.ev.xid):
                log.debug("Xid %d on %s: not reported (xid.only, xid.ignore)", p.ev.xid, p.ev.gpu_key)
                self.recent.add(p.ev, None, p.pids[0])  # it still explains a dump
                return False
            if p.no_joins:
                p.event = self.build_event(p, {})
            elif not stopping and self._wait_for_api(p, now):
                return True
            else:
                p.event = self.build_event(p, compose([self._sidecar_match(p), p.api_match]))
        return self._wait_for_send(p, now)

    def _sidecar_match(self, p: _Pending) -> Optional[Match]:
        if self.sidecars is None:
            return None
        pids, exclusive = p.pids
        return self.sidecars.find_for_xid(
            p.ev, pids, exclusive, started=lambda pid: procinfo.start_time(pid, self.proc),
            last_seen=lambda pid: self.tracker.last_seen(p.ev.gpu_uuid, pid),
            process_started=p.process.get("started"))

    def _wait_for_api(self, p: _Pending, now: float) -> bool:
        """Move the Sentry API join on. True while the Xid should wait for it.

        Polls until ``wait_seconds`` after the Xid, but until two polls got an answer (a match by
        time needs a second one) for up to ``2 * poll_seconds`` more.
        """
        if self.lookup is None:
            return False
        cfg = self.cfg.join
        if p.lookup_until == 0.0:
            # A late Xid (clock skew, replay) gets its wait from now.
            p.lookup_until = max(p.ev.timestamp, now - self.merge_window) + cfg.wait_seconds
        hard_stop = p.lookup_until + 2 * cfg.poll_seconds
        if p.lookup is None:
            if now >= (p.lookup_until if p.lookups >= 2 else hard_stop):
                return False
            if now < p.next_lookup:
                return True
            p.next_lookup = now + cfg.poll_seconds
            pids, exclusive = p.pids
            env = p.process.get("job_env") or {}
            p.lookup = self.lookup_executor.submit(
                self.lookup.query, p.ev, before=cfg.window_seconds,
                after=cfg.wait_seconds + cfg.window_seconds, pids=pids, exclusive=exclusive,
                allow_time=p.lookups >= 1,
                host=env.get("POD_NAME") or env.get("KUBERNETES_POD_NAME") or env.get("HOSTNAME"))
        if not p.lookup.done():
            if now < hard_stop:
                return True
            log.warning("Xid %d: Sentry API lookup still running at the %.0f s cap; sending "
                        "without the SDK join", p.ev.xid, hard_stop - p.ev.timestamp)
            return False
        lookup, p.lookup = p.lookup, None
        try:
            p.api_match = lookup.result()
            p.lookups += 1
        except LookupFailed:
            pass
        except Exception as e:
            log.warning("Xid %d: Sentry API lookup raised %r; sending without the SDK join", p.ev.xid, e)
            return False
        return p.api_match is None and now < (p.lookup_until if p.lookups >= 2 else hard_stop)

    def build_event(self, p: _Pending, join: dict) -> dict:
        event = xid_event(p.ev, self.cfg.node_name, self.cfg.environment, self.inventory,
                          self.cfg.xid.fingerprint, p.process if self.cfg.xid.user_from_process else {}, join)
        event["level"] = self.cfg.xid.levels.get(p.ev.xid, event["level"])
        return event

    def _wait_for_send(self, p: _Pending, now: float) -> bool:
        """Send the Xid's event, with retries. True until it is sent or dropped.

        Until Relay accepts the key, one Xid at a time checks it and the others wait.
        """
        if self.transport is None:
            log.info("no DSN; would send Xid %d on %s", p.ev.xid, p.ev.gpu_key)
            return False
        if p.sending is None:
            if now < p.next_send or (not self._key_checked and now < self._next_key_check):
                return True
            self._next_key_check = now + KEY_CHECK_SECONDS
            p.sending = self.send_executor.submit(self._send_xid, self.transport, p.event)
        if not p.sending.done():
            return True
        sending, p.sending = p.sending, None
        try:
            eid = sending.result()
        except KeyRefused as e:
            log.error("XID EVENTS ARE NOT BEING SENT: %s. %d wait until Relay accepts the key (at most %d; "
                      "a restart loses them)", e, len(self._pending), MAX_PENDING)
            return True
        except SendError as e:
            p.attempts += 1
            if e.retryable and p.attempts < MAX_SEND_ATTEMPTS:
                delay = e.retry_after or min(120.0, 2.0 ** p.attempts)
                p.next_send = now + delay
                log.warning("Xid %d: send failed (%s); retrying in %.0fs", p.ev.xid, e, delay)
                return True
            log.error("Xid %d: dropped after %d attempt(s): %s", p.ev.xid, p.attempts, e)
            return False
        self.recent.add(p.ev, eid, p.pids[0])
        self.sent.append((p.ev, eid))
        log.info("sent Xid %d (%s) gpu=%s pid=%s source=%s as event %s", p.ev.xid, p.ev.name,
                 p.ev.gpu_uuid or p.ev.pci_bus_id, p.ev.pid, p.ev.source, eid)
        return False

    def _send_xid(self, transport: Any, event: Optional[dict]) -> str:
        if not self._key_checked:
            transport.check_key()
            self._key_checked = True
        return transport.send(event)

    def stop(self) -> None:
        """Make :meth:`run_forever` return. Safe in a signal handler."""
        self._stop.set()

    def close(self) -> None:
        """Send what is pending, then stop everything."""
        self._stop.set()
        if self._nvml_watcher:
            self._nvml_watcher.stop()
        for t in self._threads:  # they hand in their last Xid (except stdin, which blocks)
            t.join(timeout=2)
        self.drain()
        for executor in (self.lookup_executor, self.send_executor):
            executor.shutdown(wait=False, cancel_futures=True)
        if self.dump_watcher:
            self.dump_watcher.stop()
        if self.nvml is not None:
            try:
                self.nvml.nvmlShutdown()
            except Exception:
                pass
