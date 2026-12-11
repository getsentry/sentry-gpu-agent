"""Read dump sidecars: the JSON the SDK writes next to a dump before any crash.

Any pod that can write to the dump directory can write a sidecar, so a file here may be broken or
hostile. :func:`load_sidecar` never raises and never blocks: it returns a dict whose fields have the
types the rest of the agent expects, or ``None``. A bad ``*.nvcudmp.json`` is renamed to
``<name>.bad``, so it is looked at once and stays on disk for a human.
"""

from __future__ import annotations

import errno
import json
import logging
import math
import os
import re
import stat
import time
from typing import Any, Optional

from .dumpdir import as_pid, open_file, rename

log = logging.getLogger(__name__)

MAX_SIDECAR_BYTES = 512 * 1024  # it goes into the event, and Relay refuses events over 1 MiB
BAD_SUFFIX = ".bad"
# A file that doesn't parse may still be being written: leave it alone for this long.
BAD_GRACE_SECONDS = 10.0

_SIDECAR_NAME = re.compile(r"\.nvcudmp(\.gz)?\.json$")
_DICTS = ("tags", "contexts", "options", "user")
_CONTEXT_DICTS = ("gpu", "job", "process", "trace")
_STRINGS = ("trace_id", "gpu_uuid", "release", "environment", "server_name", "dist", "platform",
            "dsn", "reason")
_OPTION_STRINGS = ("dsn", "release", "environment", "server_name", "dist")
_REDACT_OPTIONS = ("dsn", "http_proxy", "https_proxy", "ca_certs", "cert_file", "key_file")
_JOB_TAGS = (("job.id", "id"), ("rank", "rank"), ("local_rank", "local_rank"))
_logged: dict[str, tuple[int, int]] = {}  # path → (mtime_ns, size) already complained about


class _Bad(Exception):
    pass


def load_sidecar(path: str) -> Optional[dict]:
    """The sidecar at ``path``, checked and cleaned, or ``None`` if it can't be used."""
    info: Optional[os.stat_result] = None
    try:
        # A FIFO must not hang us, and a symlink must not make us attach some other file.
        with os.fdopen(open_file(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:  # 0: just replaced by the SDK
                raise _Bad("not a plain file")
            raw = f.read(MAX_SIDECAR_BYTES + 1)
        if len(raw) > MAX_SIDECAR_BYTES:
            raise _Bad(f"larger than {MAX_SIDECAR_BYTES} bytes")
        return clean(json.loads(raw, parse_constant=lambda _: None))  # NaN is not valid JSON
    except _Bad as e:
        _reject(path, str(e), info)
    except OSError as e:
        if e.errno == errno.ELOOP:
            _reject(path, "a symlink", None)
        elif e.errno != errno.ENOENT:
            _log_once(path, info, f"cannot read sidecar {path}: {e}")
    except (ValueError, RecursionError) as e:  # not JSON, not UTF-8, nested too deep
        _reject(path, f"not valid JSON ({type(e).__name__})", info)
    except Exception as e:
        _reject(path, f"unreadable ({type(e).__name__})", info)
    return None


def clean(side: Any) -> dict:
    """Check the shape (raises :class:`_Bad`) and drop single values of the wrong type."""
    if not isinstance(side, dict):
        raise _Bad(f"a {type(side).__name__}, not an object")
    out = dict(side)
    for key in _DICTS:
        _want_dict(out, key, key)
    contexts = out.get("contexts")
    if contexts is not None:
        contexts = out["contexts"] = {k: v for k, v in contexts.items() if v is not None}
        for key in _CONTEXT_DICTS:
            _want_dict(contexts, key, f"contexts.{key}")
        out["contexts"] = {k: v for k, v in contexts.items() if isinstance(v, dict)}
    if out.get("tags") is not None:
        out["tags"] = {k: v for k, v in out["tags"].items()
                       if v is not None and not isinstance(v, (dict, list))}
    for key in _STRINGS:
        _want_string(out, key)
    if out.get("options") is not None:
        out["options"] = dict(out["options"])
        for key in _OPTION_STRINGS:
            _want_string(out["options"], key)
    for holder, key in ((out.get("tags"), "gpu.uuid"), ((out.get("contexts") or {}).get("gpu"), "uuid"),
                        ((out.get("contexts") or {}).get("trace"), "trace_id")):
        if holder:
            _want_string(holder, key)
    armed = out.get("armed_at")
    if armed is not None and (isinstance(armed, bool) or not isinstance(armed, (int, float))
                              or not 0 <= armed < 1e11 or math.isnan(armed)):
        del out["armed_at"]
    fp = out.get("fingerprint")
    if fp is not None and not (isinstance(fp, list) and all(isinstance(x, str) for x in fp)):
        del out["fingerprint"]
    return out


def _want_dict(holder: dict, key: str, label: str) -> None:
    value = holder.get(key)
    if value is not None and not isinstance(value, dict):
        raise _Bad(f"{label} is a {type(value).__name__}, not an object")


def _want_string(holder: dict, key: str) -> None:
    value = holder.get(key)
    if value is None:
        return
    if not isinstance(value, str) or "\0" in value or any(0xD800 <= ord(c) <= 0xDFFF for c in value):
        del holder[key]


def _reject(path: str, why: str, info: Optional[os.stat_result]) -> None:
    """Log a bad file and, if it is a dump sidecar that isn't still being written, move it aside."""
    age = time.time() - info.st_mtime if info is not None else BAD_GRACE_SECONDS
    if not _SIDECAR_NAME.search(path):
        _log_once(path, info, f"ignoring {path}: {why}")  # not ours to rename
        return
    if age < BAD_GRACE_SECONDS:
        log.debug("sidecar %s: %s; it may still be being written", path, why)
        return
    try:
        rename(path, path + BAD_SUFFIX)
        log.warning("bad sidecar %s: %s; moved to %s%s", path, why, os.path.basename(path), BAD_SUFFIX)
    except OSError as e:
        _log_once(path, info, f"bad sidecar {path}: {why}; ignored (cannot move it aside: {e})")


def _log_once(path: str, info: Optional[os.stat_result], message: str) -> None:
    key = (info.st_mtime_ns, info.st_size) if info is not None else (0, 0)
    if _logged.get(path) == key:
        return
    if len(_logged) > 1000:
        _logged.clear()
    _logged[path] = key
    log.warning("%s", message)


# --- what a sidecar says ---------------------------------------------------------------------------


def _context(side: dict, name: str) -> dict:
    return (side.get("contexts") or {}).get(name) or {}


def sidecar_pid(side: dict) -> Optional[int]:
    """The pid, from the places sentry-python puts it."""
    for value in (side.get("pid"), (side.get("tags") or {}).get("process.pid"), _context(side, "process").get("pid")):
        pid = as_pid(value)
        if pid is not None:
            return pid
    return None


def sidecar_trace_id(side: dict) -> Optional[str]:
    return side.get("trace_id") or _context(side, "trace").get("trace_id")


def sidecar_gpu_uuid(side: dict) -> Optional[str]:
    return side.get("gpu_uuid") or (side.get("tags") or {}).get("gpu.uuid") or _context(side, "gpu").get("uuid")


def sidecar_option(side: dict, key: str) -> Any:
    """A field that is top-level in a flat sidecar and under ``options`` in sentry-python's."""
    return side.get(key) or (side.get("options") or {}).get(key)


def sidecar_job_tags(side: dict) -> dict[str, str]:
    """``job.id``, ``rank`` and ``local_rank``, from ``tags`` or else ``contexts.job``."""
    tags = side.get("tags") or {}
    out: dict[str, str] = {}
    for tag, key in _JOB_TAGS:
        value = tags[tag] if tag in tags else _context(side, "job").get(key)
        if value is not None and value != "" and not isinstance(value, (dict, list, bool)):
            out[tag] = str(value)
    return out


def armed_at(path: str, side: dict) -> float:
    """When the sidecar was written: ``armed_at``, else the file's mtime."""
    if side.get("armed_at") is not None:
        return float(side["armed_at"])
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def user_name(user: Optional[dict]) -> Optional[str]:
    """One name per person, picked in the order of Sentry's ``user.display``, so that a user from
    a sidecar and the same user from the events API count as one."""
    for key in ("email", "username", "id"):
        value = (user or {}).get(key)
        if value and isinstance(value, (str, int)):
            return str(value)
    return None


def redacted(side: dict) -> dict:
    """The sidecar as attached to the event: without the DSN, proxy or certificate settings."""
    out = {k: v for k, v in side.items() if k != "dsn"}
    if isinstance(out.get("options"), dict):
        out["options"] = {k: v for k, v in out["options"].items() if k not in _REDACT_OPTIONS}
    return out
