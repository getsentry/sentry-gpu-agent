"""Watch a directory for CUDA coredumps and upload each one as soon as it is finished.

A dump is finished when it has not changed for ``settle_seconds`` and its process has exited: the
driver calls ``abort()`` only after the dump is written, and a gzip pipe grows until its reader exits.

Each dump goes out as one envelope: an event, the dump as an ``event.nv_cudadump`` attachment
(gzipped when big) and its sidecar. Before that it is claimed, so that the SDK's watcher and this
agent never both send it:

1. Skip ``X`` if ``X.uploading`` (claimed) exists, or an ``X.sent`` (done) that is of this dump.
2. Claim it with an atomic ``rename(X, X.uploading)``, then look for ``X.sent`` again.
3. Success: delete the dump and its sidecar, or (``after_upload = "keep"``, or Relay can't confirm the
   key) write ``X.sent`` and rename it back to ``X``. Failure: rename it back, to be retried.
4. A claim older than ``claim_timeout_seconds`` (its uploader died) is renamed back.

A dump that stays on disk after that is deleted ``delete_after_days`` later.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import gzip
import json
import logging
import os
import stat
import tempfile
import threading
import time
import uuid
from typing import Any, BinaryIO, Callable, Optional, cast

from .coredump import implied_xid
from .dumpdir import (CLAIM_SUFFIX, SDK_DUMP_NAME, SENT_SUFFIX, dump_paths_for, listing, open_file,
                      pid_from_dump_name, rename, sidecar_path_for, strip_dump_suffix, unlink)
from .envelope import Attachment, Dsn, SendError
from .events import dump_event
from .join import RecentXids
from .procinfo import pid_alive
from .sidecar import load_sidecar, redacted, sidecar_gpu_uuid, sidecar_option, sidecar_pid

log = logging.getLogger(__name__)

PID_WAIT_LIMIT_SECONDS = 600  # stable this long → upload even if the pid looks alive (pid reuse)
TEAPOT_RAW_LIMIT = 256 * 1024 * 1024  # Teapot refuses uncompressed dumps above this
MAX_SEND_ATTEMPTS = 40  # over a day
CHUNK = 1024 * 1024
CLEANUP_SECONDS = 3600
MAX_MARKER_BYTES = 4096


@dataclasses.dataclass
class _Seen:
    size: int
    ctime_ns: int  # changes when the dump is written to, and when the SDK claims and releases it
    first_seen: float
    stable_since: float
    attempts: int = 0
    next_try: float = 0.0

    def back_off(self, now: float, delay: Optional[float] = None) -> float:
        delay = delay or 2.0 ** min(self.attempts, 12)
        self.next_try = now + delay
        return delay


def _unlink(path: str) -> bool:
    """Delete a file. True when it is gone."""
    try:
        unlink(path)
    except FileNotFoundError:
        pass
    except OSError as e:
        log.warning("cannot delete %s: %s", path, e)
        return False
    return True


def _release(claimed: str) -> None:
    """Undo a claim, without overwriting a dump that has since got the same name."""
    path = claimed.removesuffix(CLAIM_SUFFIX)
    if os.path.lexists(path):
        stem = strip_dump_suffix(path)
        path = f"{stem}.{time.time_ns()}{path[len(stem):]}"
    rename(claimed, path)


def _open_dump(path: str) -> BinaryIO:
    """Open a dump, and nothing else: a link could name any file on the node."""
    fd = open_file(path, os.O_RDONLY | os.O_NONBLOCK)
    f = os.fdopen(fd, "rb")
    if not _is_plain_file(os.fstat(fd)):
        f.close()
        raise OSError(f"{path} is not a plain file")
    return f


def _is_plain_file(st: os.stat_result) -> bool:
    return stat.S_ISREG(st.st_mode) and st.st_nlink == 1


class StateStore:
    """Remembers dumps that stay on disk with no ``.sent`` marker, across restarts.

    With ``retry_failed``, the failed ones count as new until they are recorded again.
    """

    def __init__(self, path: str, retry_failed: bool = False):
        self.path = path
        self._data: dict[str, dict] = {}
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            data = {}
        if isinstance(data, dict):
            self._data = {k: v for k, v in data.items() if isinstance(v, dict)
                          and (os.path.lexists(k) or os.path.lexists(k + CLAIM_SUFFIX))}
        self._retry = {k for k, v in self._data.items() if retry_failed and v.get("status") == "failed"}

    def _record_of(self, path: str, st: os.stat_result) -> Optional[dict]:
        rec = self._data.get(path)
        return rec if rec and (rec.get("size"), rec.get("mtime_ns")) == (st.st_size, st.st_mtime_ns) else None

    def handled(self, path: str, st: os.stat_result) -> Optional[dict]:
        """The record of a dump that is done."""
        return None if path in self._retry else self._record_of(path, st)

    def record(self, path: str, st: os.stat_result, status: str, event_id: Optional[str]) -> None:
        before = self._record_of(path, st) or {}
        at = before.get("at") if before.get("status") == status else None  # a failed retry keeps its age
        self._data[path] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "status": status,
                            "event_id": event_id, "at": at if isinstance(at, float) else time.time()}
        self._retry.discard(path)
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self._data, f)
            os.replace(tmp, self.path)
        except OSError as e:
            log.warning("cannot write state file %s: %s", self.path, e)


class DumpWatcher:
    def __init__(self, cfg: Any, node: str, environment: str, send: Callable[..., str],
                 recent_xids: Optional[RecentXids] = None, join_window: float = 30.0,
                 inventory: Any = None, proc: str = "/proc",
                 check_key: Callable[[Optional[str]], bool] = lambda dsn: True):
        self.cfg = cfg
        self.node = node
        self.environment = environment
        self.send = send  # send(event, attachments[, dsn]) -> event id; raises SendError
        self.check_key = check_key  # check_key(dsn) -> False when Relay can't tell; raises SendError
        self.recent_xids = recent_xids
        self.join_window = join_window
        self.inventory = inventory
        self.proc = proc
        self.state = StateStore(cfg.state_file, retry_failed=cfg.retry_refused)
        self._seen: dict[str, _Seen] = {}
        self._refused: set[str] = set()
        self._next_cleanup = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        os.makedirs(self.cfg.directory, exist_ok=True)
        if self.cfg.use_sidecar_dsn and not self.cfg.dsn_allowlist:
            log.warning("dumps.use_sidecar_dsn is on but dumps.dsn_allowlist is empty: every sidecar DSN "
                        "will be ignored and dumps go to the agent's DSN")
        self._thread = threading.Thread(target=self._run, name="dump-watcher", daemon=True)
        self._thread.start()
        log.info("watching %s for CUDA coredumps", self.cfg.directory)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:
                log.exception("dump watcher tick failed")
            self._stop.wait(self.cfg.poll_seconds)

    def tick(self, now: Optional[float] = None) -> list[str]:
        """Scan once and upload every finished dump. Returns the event ids sent."""
        now = time.time() if now is None else now
        sent = []
        for path in self.ready(now):
            try:
                eid = self.process(path, now)
            except Exception as e:  # disk full, no permission, ...: this dump waits, the others go on
                seen = self._seen[path]
                seen.attempts += 1
                log.error("%s: %s: %s; retrying in %.0fs", path, type(e).__name__, e, seen.back_off(now),
                          exc_info=not isinstance(e, OSError))
                continue
            if eid:
                sent.append(eid)
        if now >= self._next_cleanup:
            self._next_cleanup = now + CLEANUP_SECONDS
            self.delete_old(now)
        return sent

    # --- detection ---------------------------------------------------------------------------

    def _is_dump_name(self, name: str) -> bool:
        return not name.startswith(".") and any(fnmatch.fnmatch(name, p) for p in self.cfg.patterns)

    def _listing(self) -> list[tuple[str, str]]:
        return listing(self.cfg.directory, self.cfg.scan_subdirectories)

    def ready(self, now: float) -> list[str]:
        """The dumps that are finished and due."""
        self.release_stale_claims(now)
        out = []
        present = set()
        for path in (os.path.join(d, n) for d, n in self._listing() if self._is_dump_name(n)):
            try:
                st = os.lstat(path)
            except OSError:
                continue
            present.add(path)
            if not _is_plain_file(st):
                if path not in self._refused:
                    log.warning("ignoring %s: not a plain file", path)
                    self._refused.add(path)
                continue
            if (os.path.lexists(path + CLAIM_SUFFIX) or self._sent_at(path, st) is not None
                    or self.state.handled(path, st)):
                continue
            seen = self._seen.get(path)
            if seen is None:
                self._seen[path] = _Seen(st.st_size, st.st_ctime_ns, now, now)
                continue
            if (seen.size, seen.ctime_ns) != (st.st_size, st.st_ctime_ns):
                seen.size, seen.ctime_ns, seen.stable_since = st.st_size, st.st_ctime_ns, now
                continue
            stable = now - seen.stable_since
            if st.st_size == 0 or stable < self.cfg.settle_seconds or now < seen.next_try:
                continue
            if self.cfg.wait_for_pid_exit and stable < PID_WAIT_LIMIT_SECONDS:
                side_path = sidecar_path_for(path, st.st_uid)
                side = (load_sidecar(side_path) if side_path else None) or {}
                pid = sidecar_pid(side) or pid_from_dump_name(path)
                if pid is not None and pid_alive(pid, self.proc):
                    continue
            out.append(path)
        for gone in self._seen.keys() - present:
            del self._seen[gone]
        self._refused &= present
        return out

    def release_stale_claims(self, now: float) -> None:
        for d, n in self._listing():
            if not n.endswith(CLAIM_SUFFIX) or not self._is_dump_name(n.removesuffix(CLAIM_SUFFIX)):
                continue
            claimed = os.path.join(d, n)
            try:
                # rename() updates ctime, so that is when it was claimed
                if now - os.lstat(claimed).st_ctime < self.cfg.claim_timeout_seconds:
                    continue
                _release(claimed)
                log.warning("released stale claim %s", claimed)
            except OSError:
                continue

    # --- upload ------------------------------------------------------------------------------

    def process(self, path: str, now: float) -> Optional[str]:
        """Claim, send and put away one dump. Returns its event id, None if it wasn't sent."""
        claimed = path + CLAIM_SUFFIX
        if os.path.lexists(claimed):
            return None
        try:
            rename(path, claimed)
        except FileNotFoundError:  # the SDK's watcher was first
            return None
        delete = False
        try:
            with _open_dump(claimed) as dump:
                st = os.fstat(dump.fileno())
                if self._sent_at(path, st) is not None:  # sent and released since we looked
                    return None
                try:
                    eid, status = self._upload(path, dump, st)
                except SendError as e:
                    self._send_failed(path, st, e, now)
                    return None
            self._seen.pop(path, None)
            delete = status == "uploaded" and self.cfg.after_upload == "delete"
            put_away = self._delete(path, st.st_uid) if delete else self._mark_sent(path, eid, status)
            if not put_away:
                self.state.record(path, st, status, eid)
            return eid
        finally:
            if not delete:
                try:
                    _release(claimed)
                except OSError as e:
                    log.error("cannot release claim %s: %s", claimed, e)

    def _send_failed(self, path: str, st: os.stat_result, error: SendError, now: float) -> None:
        seen = self._seen[path]
        seen.attempts += 1
        if error.retryable and seen.attempts < MAX_SEND_ATTEMPTS:
            log.warning("%s: upload failed (%s); retrying in %.0fs", path, error,
                        seen.back_off(now, error.retry_after))
        else:
            log.error("%s: upload failed for good: %s", path, error)
            self.state.record(path, st, "failed", None)

    def _delete(self, path: str, owner: int) -> bool:
        side_path = sidecar_path_for(path, owner)
        if side_path:
            _unlink(side_path)
        return _unlink(path + CLAIM_SUFFIX)

    def _mark_sent(self, path: str, eid: str, status: str) -> bool:
        try:
            with open(path + SENT_SUFFIX, "x", opener=open_file) as f:  # "x" never writes through a planted symlink
                json.dump({"event_id": eid, "status": status, "by": "sentry-gpu-agent", "at": time.time()}, f)
        except OSError as e:
            log.error("cannot write %s%s: %s", path, SENT_SUFFIX, e)
            return False
        return True

    # --- cleanup -----------------------------------------------------------------------------

    def delete_old(self, now: float) -> None:
        """Delete dumps that were too big, failed for good, or were sent and kept."""
        if not self.cfg.delete_after_days:
            return
        for path in (os.path.join(d, n) for d, n in self._listing() if self._is_dump_name(n)):
            try:
                self._delete_if_old(path, now)
            except FileNotFoundError:  # claimed or deleted since we looked
                continue
            except Exception as e:
                log.warning("cannot delete old dump %s: %s: %s", path, type(e).__name__, e)

    def _delete_if_old(self, path: str, now: float) -> None:
        st = os.lstat(path)
        claimed = path + CLAIM_SUFFIX
        if not _is_plain_file(st) or self._old_since(path, st, now) is None or os.path.lexists(claimed):
            return
        rename(path, claimed)  # nobody starts an upload of it now
        deleted = False
        try:
            with _open_dump(claimed) as dump:
                st = os.fstat(dump.fileno())
            done_at = self._old_since(path, st, now)
            if done_at is None:  # replaced since we looked
                return
            side_path = self._sidecar_to_delete(path, st, done_at)
            deleted = _unlink(claimed)
        finally:
            if not deleted:
                _release(claimed)
        if deleted:
            log.info("deleted old dump %s", path)
            if side_path and _unlink(side_path):
                log.info("deleted its sidecar %s", side_path)
            _unlink(path + SENT_SUFFIX)

    def _old_since(self, path: str, st: os.stat_result, now: float) -> Optional[float]:
        """When the agent was done with this dump, if that is long enough ago to delete it."""
        at = self._sent_at(path, st) or (self.state.handled(path, st) or {}).get("at")
        return at if isinstance(at, float) and now - at > self.cfg.delete_after_days * 86400 else None

    def _sent_at(self, path: str, st: os.stat_result) -> Any:
        """When this dump was sent, by its ``.sent`` marker. None for a marker that others may have
        planted or moved, or that is of an earlier dump."""
        try:
            with os.fdopen(open_file(path + SENT_SUFFIX, os.O_RDONLY | os.O_NONBLOCK), "rb") as f:
                info = os.fstat(f.fileno())
                marker = json.loads(f.read(MAX_MARKER_BYTES))
        except (OSError, ValueError, RecursionError):
            return None
        if not _is_plain_file(info) or not isinstance(marker, dict):
            return None
        if marker.get("event_id") == self._event_id(path, st) and info.st_uid in (st.st_uid, os.geteuid()):
            return marker.get("at")
        at = marker.get("sent_at")  # sentry-python's
        return at if isinstance(at, float) and info.st_uid == st.st_uid and st.st_mtime <= at else None

    def _sidecar_to_delete(self, path: str, st: os.stat_result, done_at: float) -> Optional[str]:
        """The dump's sidecar, unless another dump, or a process still to crash, needs it."""
        side_path = sidecar_path_for(path, st.st_uid)
        if side_path is None:
            return None
        side = os.lstat(side_path)
        shared = any(os.path.lexists(p + s) for p in dump_paths_for(side_path) if p != path
                     for s in ("", CLAIM_SUFFIX))
        return None if shared or not _is_plain_file(side) or side.st_mtime > done_at else side_path

    # --- sending -----------------------------------------------------------------------------

    def _event_id(self, path: str, st: os.stat_result) -> str:
        """The same on every try, also after a restart and, for the SDK's dumps, when the SDK sends it."""
        name = os.path.basename(path)
        key = name if SDK_DUMP_NAME.search(name) else f"{self.node} {path} {st.st_mtime_ns}"
        return uuid.uuid5(uuid.NAMESPACE_URL, key).hex

    def _upload(self, path: str, dump: BinaryIO, st: os.stat_result) -> tuple[str, str]:
        """Send one claimed dump. Returns its event id, and ``uploaded``, ``unconfirmed`` or ``too_large``."""
        name = os.path.basename(path)
        already_gz = name.endswith(".gz")
        side_path = sidecar_path_for(path, st.st_uid)
        side = (load_sidecar(side_path) if side_path else None) or {}
        event_id = self._event_id(path, st)
        compressed: Optional[BinaryIO] = None
        if self.cfg.compress == "gzip" and not already_gz and st.st_size > self.cfg.gzip_min_bytes:
            compressed = self._gzip(dump, path)
            if compressed is None and st.st_size > min(self.cfg.max_upload_bytes, TEAPOT_RAW_LIMIT):
                raise OSError("too big to send uncompressed, and it can't be gzipped now")
        body = compressed or dump
        try:
            gz = already_gz or compressed is not None
            if not gz and st.st_size > TEAPOT_RAW_LIMIT:
                log.warning("%s: sending %d bytes uncompressed (dumps.compress = %r); Teapot refuses raw "
                            "dumps over %d bytes", path, st.st_size, self.cfg.compress, TEAPOT_RAW_LIMIT)
            upload_size = os.fstat(body.fileno()).st_size
            status = "too_large" if upload_size > self.cfg.max_upload_bytes else "uploaded"
            xid = implied_xid(dump, already_gz)

            def event_from(side: dict) -> dict:
                return dump_event(
                    name, side, event_id=event_id, size=st.st_size, upload_size=upload_size, gzipped=gz, status=status,
                    first_seen=self._seen[path].first_seen, finished=st.st_mtime, node=self.node,
                    environment=self.environment, inventory=self.inventory, implied_xid=xid,
                    xid=self.recent_xids.find(
                        sidecar_pid(side) or pid_from_dump_name(name), sidecar_gpu_uuid(side),
                        self._seen[path].first_seen, st.st_mtime, self.join_window) if self.recent_xids else None)

            try:
                event = event_from(side)
            except Exception:  # a sidecar must never cost us the dump
                log.exception("%s: cannot use its sidecar; sending the dump without it", path)
                side = {}
                event = event_from(side)
            attachments: list[Attachment] = []
            if status == "uploaded":
                attachments.append(Attachment(
                    name + (".gz" if compressed else ""), "event.nv_cudadump",
                    "application/gzip" if gz else "application/octet-stream", file=body))
            else:
                if compressed:  # compressing stopped at the limit
                    event["contexts"]["cuda_coredump"]["upload_size_is_minimum"] = True
                log.warning("%s: %d bytes to upload is over max_upload_bytes; sending the event only",
                            path, upload_size)
            if side and side_path:
                attachments.append(Attachment(os.path.basename(side_path), content_type="application/json",
                                              data=json.dumps(redacted(side), indent=1).encode()))
            dsn = self.allowed_sidecar_dsn(side, path)
            confirmed = self.check_key(dsn)
            eid = self.send(event, tuple(attachments), *([dsn] if dsn else []))
            if status == "uploaded" and not confirmed:
                status = "unconfirmed"
        finally:
            if compressed:
                compressed.close()
        log.info("%s: %s (%d bytes raw, %d to send) as event %s", path, status, st.st_size, upload_size, eid)
        return eid, status

    def _gzip(self, src: BinaryIO, path: str) -> Optional[BinaryIO]:
        """Gzip a dump into an unnamed temp file in ``temp_dir`` (by default next to the dump).

        Stops just past ``max_upload_bytes``, which is too large to send anyway. None when no temp
        file can be written: the dump then goes raw.
        """
        out: Optional[BinaryIO] = None
        try:
            src.seek(0)
            out = cast(BinaryIO, tempfile.TemporaryFile(dir=self.cfg.temp_dir or os.path.dirname(path)))
            with gzip.GzipFile("", "wb", compresslevel=6, fileobj=out) as dst:
                while chunk := src.read(CHUNK):
                    dst.write(chunk)
                    if out.tell() > self.cfg.max_upload_bytes:
                        break
            out.flush()
            return out
        except OSError as e:
            if out:
                out.close()
            log.warning("%s: cannot gzip it (%s); sending it uncompressed. Check dumps.temp_dir.", path, e)
            return None

    def allowed_sidecar_dsn(self, side: dict, path: str) -> Optional[str]:
        """The sidecar's DSN if it may be used; None means the agent's own."""
        dsn = sidecar_option(side, "dsn")
        if not dsn or not self.cfg.use_sidecar_dsn:
            return None
        try:
            host = Dsn.parse(dsn).host.lower()
        except ValueError:
            log.warning("%s: sidecar DSN is malformed; ignoring it, sending to the agent's DSN", path)
            return None
        if host not in {h.lower() for h in self.cfg.dsn_allowlist}:
            log.warning("%s: sidecar DSN host %r is not in dumps.dsn_allowlist; ignoring it, "
                        "sending to the agent's DSN", path, host)
            return None
        return dsn
