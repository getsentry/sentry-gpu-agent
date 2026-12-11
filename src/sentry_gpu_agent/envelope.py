"""Build Sentry envelopes and send them to Relay. Standard library only.

An envelope is ``header\\n`` followed by items of ``item-header\\npayload\\n``. Attached files
(CUDA dumps) are read from disk as they are sent, so nothing is held in memory or in a temp file.
"""

from __future__ import annotations

import dataclasses
import http.client
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import BinaryIO, Iterator, Optional, Union

from . import __version__

log = logging.getLogger(__name__)

CHUNK = 1024 * 1024
USER_AGENT = f"sentry-gpu-agent/{__version__}"


@dataclasses.dataclass(frozen=True)
class Dsn:
    scheme: str
    public_key: str
    host: str
    port: Optional[int]
    path_prefix: str
    project_id: str

    @classmethod
    def parse(cls, dsn: str) -> "Dsn":
        u = urllib.parse.urlsplit(dsn)
        if u.scheme not in ("http", "https") or not u.username or not u.hostname or not u.path.strip("/") \
                or not re.fullmatch("[!-~]+", dsn):  # ASCII: it goes into headers
            raise ValueError("DSN must look like https://<public_key>@host[:port]/<project_id>")
        path = u.path.rstrip("/")
        prefix, _, project = path.rpartition("/")
        return cls(u.scheme, u.username, u.hostname, u.port, prefix, project)

    @property
    def netloc(self) -> str:
        return f"{self.host}:{self.port}" if self.port else self.host

    @property
    def envelope_url(self) -> str:
        return self._api_url("envelope")

    @property
    def upload_url(self) -> str:
        return self._api_url("upload")

    def _api_url(self, endpoint: str) -> str:
        return f"{self.scheme}://{self.netloc}{self.path_prefix}/api/{self.project_id}/{endpoint}/"

    def __str__(self) -> str:  # never log the key
        return f"{self.scheme}://***@{self.netloc}{self.path_prefix}/{self.project_id}"

    def to_url(self) -> str:
        return f"{self.scheme}://{self.public_key}@{self.netloc}{self.path_prefix}/{self.project_id}"


@dataclasses.dataclass
class Attachment:
    filename: str
    attachment_type: str = "event.attachment"
    content_type: Optional[str] = None
    data: bytes = b""
    file: Optional[BinaryIO] = None  # sent instead of data


def new_event_id() -> str:
    return uuid.uuid4().hex


class AttachmentError(Exception):
    """An attached file can't be read, or changed while it was being sent."""


class Envelope:
    """An envelope as chunks: iterate to send it."""

    def __init__(self) -> None:
        self._parts: list[Union[bytes, tuple[BinaryIO, int]]] = []
        self.length = 0

    def add(self, data: bytes) -> None:
        self._parts.append(data)
        self.length += len(data)

    def add_file(self, f: BinaryIO, size: int) -> None:
        self._parts.append((f, size))
        self.length += size

    def __iter__(self) -> Iterator[bytes]:
        for part in self._parts:
            if isinstance(part, bytes):
                yield part
                continue
            f, left = part
            try:
                f.seek(0)
                while left:
                    chunk = f.read(min(left, CHUNK))
                    if not chunk:
                        raise AttachmentError("attachment got shorter while it was being sent")
                    left -= len(chunk)
                    yield chunk
            except OSError as e:
                raise AttachmentError(f"cannot read attachment: {e}") from None


def build_envelope(dsn: Dsn, event: dict, attachments: tuple[Attachment, ...] = ()) -> Envelope:
    event.setdefault("event_id", new_event_id())
    out = Envelope()
    header = {"event_id": event["event_id"], "dsn": dsn.to_url(),
              "sent_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    # "replace": half a surrogate pair is not valid JSON
    payload = json.dumps(event, separators=(",", ":"), default=str, ensure_ascii=False).encode(errors="replace")
    out.add(json.dumps(header).encode() + b"\n")
    out.add(json.dumps({"type": "event", "length": len(payload),
                        "content_type": "application/json"}).encode() + b"\n" + payload + b"\n")
    for a in attachments:
        size = os.fstat(a.file.fileno()).st_size if a.file else len(a.data)
        h = {"type": "attachment", "length": size, "filename": a.filename,
             "attachment_type": a.attachment_type}
        if a.content_type:
            h["content_type"] = a.content_type
        out.add(json.dumps(h).encode() + b"\n")
        if a.file:
            out.add_file(a.file, size)
        else:
            out.add(a.data)
        out.add(b"\n")
    return out


class SendError(Exception):
    def __init__(self, message: str, retryable: bool, retry_after: Optional[float] = None,
                 status: Optional[int] = None):
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after
        self.status = status


class KeyRefused(SendError):
    pass


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """urllib would follow with a GET, and a login page would count as sent."""

    def redirect_request(self, *args: object) -> None:
        return None


_opener = urllib.request.build_opener(_NoRedirects)


class Transport:
    """POST envelopes to ``/api/<project>/envelope/``. Retries are the caller's business."""

    def __init__(self, dsn: Union[str, Dsn], timeout: float = 30.0):
        self.dsn = dsn if isinstance(dsn, Dsn) else Dsn.parse(dsn)
        self.timeout = timeout
        self._warned = False

    def send(self, event: dict, attachments: tuple[Attachment, ...] = ()) -> str:
        """Send one event (plus attachments). Returns the event id or raises :class:`SendError`."""
        body = build_envelope(self.dsn, event, attachments)
        req = urllib.request.Request(self.dsn.envelope_url, data=body, method="POST")
        req.add_header("Content-Type", "application/x-sentry-envelope")
        req.add_header("Content-Length", str(body.length))
        self._open(req)
        return event["event_id"]

    def check_key(self) -> bool:
        """True when Relay accepts the key, False when it can't tell. Raises :class:`KeyRefused`, or a
        retryable :class:`SendError` while Relay looks the key up.

        Relay answers 200 to an envelope whose key it hasn't looked up yet, and drops it later if the
        key is wrong. Its upload endpoint waits for the lookup; with a deferred length, it stores nothing.
        """
        status: Optional[int]
        try:
            status = self._open_upload({"Tus-Resumable": "1.0.0", "Upload-Defer-Length": "1"})
        except SendError as e:
            status = e.status
            if status in (401, 403):
                raise KeyRefused(f"key refused: {e}", False) from None
            if status in (None, 429) or (status == 503 and self._upload_endpoint_on()):
                raise SendError(f"cannot confirm the key yet: {e}", True, e.retry_after) from None
        if status == 201:
            return True
        if not self._warned:
            self._warned = True
            log.warning("%s cannot confirm the key (HTTP %s from its upload endpoint): dumps are sent, but "
                        "also kept on disk", self.dsn, status)
        return False

    def _upload_endpoint_on(self) -> bool:
        """Relay refuses a request without TUS headers, but when the endpoint is off, with 503 even so."""
        try:
            self._open_upload({})
        except SendError as e:
            return e.status != 503
        return True

    def _open_upload(self, headers: dict[str, str]) -> int:
        return self._open(urllib.request.Request(self.dsn.upload_url, headers=headers, method="POST"))

    def _open(self, req: urllib.request.Request) -> int:
        req.add_header("User-Agent", USER_AGENT)
        req.add_header("X-Sentry-Auth", (
            f"Sentry sentry_version=7, sentry_key={self.dsn.public_key}, sentry_client={USER_AGENT}"))
        try:
            with _opener.open(req, timeout=self.timeout) as resp:
                resp.read()
                return resp.status
        except urllib.error.HTTPError as e:
            retry_after = _retry_after(e.headers.get("Retry-After"))
            raise SendError(f"HTTP {e.code}: {_error_detail(e)}", e.code == 429 or e.code >= 500,
                            retry_after, e.code) from None
        except AttachmentError as e:
            raise SendError(str(e), True) from None
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            raise SendError(f"cannot reach {self.dsn.netloc}: {e!r}", True) from None


def _error_detail(e: urllib.error.HTTPError) -> str:
    try:
        return e.read(300).decode("utf-8", "replace")
    except (OSError, http.client.HTTPException):
        return ""


def _retry_after(value: Optional[str]) -> Optional[float]:
    try:
        return float(value) if value else None
    except ValueError:
        return None
