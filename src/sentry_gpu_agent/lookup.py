"""Find the SDK's error event for an Xid through Sentry's events API."""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from .join import Match
from .xid import XidEvent

log = logging.getLogger(__name__)

_FIELDS = ("id", "project", "trace", "timestamp", "tags[process.pid]", "tags[gpu.uuid]",
           "server_name", "user.display", "title")


class LookupFailed(Exception):
    """The events API could not be asked: not the same as "no such event"."""


class SentryLookup:
    def __init__(self, base_url: str, org: str, token: str, projects: list[int],
                 opener: Optional[Callable[[urllib.request.Request], Any]] = None, timeout: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.org = org
        self.token = token
        self.projects = projects
        self._open = opener or (lambda req: urllib.request.urlopen(req, timeout=timeout))

    def query(self, ev: XidEvent, before: float, after: float, pids: set[int], exclusive: bool = False,
              allow_time: bool = True, host: Optional[str] = None) -> Optional[Match]:
        """The SDK event of the Xid's process: on its GPU, with one of ``pids``.

        Failing that, and only with ``allow_time``, the events of the only process on the GPU;
        with ``exclusive`` (``pids`` is complete) another pid is another process. Pods share GPUs
        and pids, so a process is its ``server_name`` and pid. ``host`` is the Xid's own pod.
        """
        if not ev.gpu_uuid:
            return None
        # Checked again here, so that no row from another GPU can ever match.
        rows = [r for r in self._events(ev, before, after) if r.get("tags[gpu.uuid]") == ev.gpu_uuid]
        wanted = {str(p) for p in pids}
        found, how = [r for r in rows if _pid(r) in wanted], "pid"
        if found:
            found = [r for r in found if host and r.get("server_name") == host] or found
        elif allow_time:
            found, how = [r for r in rows if not (exclusive and _pid(r))], "time"
        if not found:
            return None
        found.sort(key=_time)
        candidates = [{"source": "sentry_api", "event_id": r.get("id"), "project": r.get("project"),
                       "timestamp": r.get("timestamp"), "pid": _pid(r) or None,
                       "server_name": r.get("server_name")} for r in found]
        if len({(r.get("server_name"), _pid(r) or r.get("id")) for r in found}) > 1:
            return Match("ambiguous", candidates)
        return Match(how, candidates, self._fields(min(found, key=lambda r: abs(_time(r) - ev.timestamp)), how))

    def _events(self, ev: XidEvent, before: float, after: float) -> list[dict]:
        params = [("dataset", "errors"), *(("field", f) for f in _FIELDS),
                  ("query", f'gpu.uuid:"{ev.gpu_uuid}" !has:xid'),
                  ("start", _utc(ev.timestamp - before)), ("end", _utc(ev.timestamp + after)),
                  ("utc", "true"), ("sort", "-timestamp"), ("per_page", "20"),
                  *(("project", str(p)) for p in self.projects or [-1])]
        url = f"{self.base_url}/api/0/organizations/{urllib.parse.quote(self.org)}/events/?" + \
            urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.token}"})
        try:
            with self._open(req) as resp:
                data = json.loads(resp.read())
        except (urllib.error.URLError, OSError, ValueError) as e:
            log.warning("Sentry API lookup failed: %s", e)
            raise LookupFailed(str(e)) from None
        return (data.get("data") if isinstance(data, dict) else None) or []

    def _fields(self, row: dict, how: str) -> dict:
        """What the Xid event takes from the SDK's event."""
        fields = {
            "sdk_event": {
                "event_id": row.get("id"), "project": row.get("project"), "title": row.get("title"),
                "timestamp": row.get("timestamp"),
                "matched_on": "pid+gpu.uuid" if how == "pid" else "gpu.uuid+time",
                "url": f"{self.base_url}/organizations/{self.org}/discover/{row.get('project')}:{row.get('id')}/",
            },
            "trace_id": row.get("trace"),
            "user": row.get("user.display"),
            "tags": {"sdk.event_id": str(row.get("id"))},
        }
        return {k: v for k, v in fields.items() if v}


def _pid(row: dict) -> str:
    return str(row.get("tags[process.pid]") or "")


def _utc(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ts))


def _time(row: dict) -> float:
    try:
        dt = datetime.fromisoformat(str(row.get("timestamp") or "").replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()
