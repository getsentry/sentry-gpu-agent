"""Configuration: a TOML file, with a few environment overrides for DaemonSets.

Environment overrides (they win over the file):
- ``SENTRY_DSN``: the DSN for Xid events (and dumps, unless ``dumps.dsn`` is set)
- ``SENTRY_GPU_AGENT_DUMPS_DSN``: the DSN for dump events
- ``NODE_NAME``: the node name (set from the downward API ``spec.nodeName``)
- ``SENTRY_ENVIRONMENT``
- the variable named by ``join.auth_token_env`` (default ``SENTRY_AUTH_TOKEN``) holds the API token

``config/sentry-gpu-agent.toml`` documents every key.
"""

from __future__ import annotations

import dataclasses
import math
import os
import re
import socket
import tomllib
from typing import Any, Mapping, Optional


LEVELS = ("fatal", "error", "warning", "info", "debug")


@dataclasses.dataclass
class XidConfig:
    sources: list[str] = dataclasses.field(default_factory=lambda: ["nvml", "kmsg"])
    kmsg_path: str = "/dev/kmsg"
    file_path: str = "/var/log/kern.log"
    group_window_seconds: float = 1.0
    merge_window_seconds: float = 2.0
    only: list[int] = dataclasses.field(default_factory=list)
    ignore: list[int] = dataclasses.field(default_factory=list)
    levels: dict[int, str] = dataclasses.field(default_factory=dict)
    fingerprint: list[str] = dataclasses.field(default_factory=lambda: ["gpu-xid", "{node}", "{xid}"])
    user_from_process: bool = True

    def reports(self, xid: int) -> bool:
        return xid not in self.ignore and (not self.only or xid in self.only)


@dataclasses.dataclass
class NvmlConfig:
    process_poll_seconds: float = 1.0
    process_memory_seconds: float = 10.0


@dataclasses.dataclass
class DumpsConfig:
    enabled: bool = True
    directory: str = "/var/lib/sentry-gpu-agent/dumps"
    patterns: list[str] = dataclasses.field(default_factory=lambda: ["*.nvcudmp", "*.nvcudmp.gz"])
    settle_seconds: float = 2.0
    poll_seconds: float = 1.0
    wait_for_pid_exit: bool = True
    compress: str = "gzip"
    gzip_min_bytes: int = 16 * 1024 * 1024
    max_upload_bytes: int = 100 * 1024 * 1024
    temp_dir: str = ""
    after_upload: str = "delete"  # "delete" or "keep"
    delete_after_days: float = 7.0
    retry_refused: bool = True
    dsn: str = ""
    state_file: str = "/var/lib/sentry-gpu-agent/state.json"
    claim_timeout_seconds: float = 3600.0  # the same as sentry-python's COREDUMP_STALE_CLAIM_SECONDS
    scan_subdirectories: bool = True
    use_sidecar_dsn: bool = False
    dsn_allowlist: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class JoinConfig:
    window_seconds: float = 30.0
    sentry_api: bool = False
    sentry_url: str = "https://sentry.io"
    org: str = ""
    projects: list[int] = dataclasses.field(default_factory=list)
    auth_token_env: str = "SENTRY_AUTH_TOKEN"
    wait_seconds: float = 15.0
    poll_seconds: float = 5.0


@dataclasses.dataclass
class Config:
    dsn: str = ""
    environment: str = "production"
    node_name: str = ""
    log_level: str = "info"
    xid: XidConfig = dataclasses.field(default_factory=XidConfig)
    nvml: NvmlConfig = dataclasses.field(default_factory=NvmlConfig)
    dumps: DumpsConfig = dataclasses.field(default_factory=DumpsConfig)
    join: JoinConfig = dataclasses.field(default_factory=JoinConfig)

    @property
    def dumps_dsn(self) -> str:
        return self.dumps.dsn or self.dsn

    def auth_token(self) -> Optional[str]:
        return os.environ.get(self.join.auth_token_env) or None


_SECTIONS = {"xid": XidConfig, "nvml": NvmlConfig, "dumps": DumpsConfig, "join": JoinConfig}


def _apply(obj: Any, data: dict, where: str) -> None:
    known = {f.name: f for f in dataclasses.fields(obj)}
    for key, value in data.items():
        if key not in known:
            raise ValueError(f"unknown config key {where}{key}")
        if key in _SECTIONS and isinstance(value, dict):
            _apply(getattr(obj, key), value, f"{key}.")
        else:
            setattr(obj, key, value)


def load(path: Optional[str] = None, env: Optional[Mapping[str, str]] = None) -> Config:
    if env is None:
        env = os.environ
    cfg = Config()
    if path:
        with open(path, "rb") as f:
            _apply(cfg, tomllib.load(f), "")
    if env.get("SENTRY_DSN"):
        cfg.dsn = env["SENTRY_DSN"]
    if env.get("SENTRY_GPU_AGENT_DUMPS_DSN"):
        cfg.dumps.dsn = env["SENTRY_GPU_AGENT_DUMPS_DSN"]
    if env.get("SENTRY_ENVIRONMENT"):
        cfg.environment = env["SENTRY_ENVIRONMENT"]
    if env.get("NODE_NAME"):
        cfg.node_name = env["NODE_NAME"]
    if not cfg.node_name:
        cfg.node_name = socket.gethostname()
    validate(cfg)
    return cfg


def _validate_xid_choice(xid: XidConfig) -> None:
    for key in ("only", "ignore"):
        numbers = getattr(xid, key)
        if not isinstance(numbers, list):
            raise ValueError(f"xid.{key} must be a list of Xid numbers, not {numbers!r}")
        for n in numbers:
            if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
                raise ValueError(f"xid.{key}: {n!r} is not an Xid number")
    both = sorted(set(xid.only) & set(xid.ignore))
    if both:
        raise ValueError(f"xid.only and xid.ignore both name {', '.join(map(str, both))}")
    if not isinstance(xid.levels, dict):
        raise ValueError(f"xid.levels must be a table of Xid number = level, not {xid.levels!r}")
    for n, level in xid.levels.items():
        if not re.fullmatch("0*[1-9][0-9]*", str(n)):
            raise ValueError(f"xid.levels: {n!r} is not an Xid number")
        if level not in LEVELS:
            raise ValueError(f"xid.levels: {level!r} for Xid {n} is not one of {', '.join(LEVELS)}")
    xid.levels = {int(n): level for n, level in xid.levels.items()}  # TOML keys are strings


def validate(cfg: Config) -> None:
    _validate_xid_choice(cfg.xid)
    bad = set(cfg.xid.sources) - {"nvml", "kmsg", "file", "stdin"}
    if bad:
        raise ValueError(f"xid.sources: unknown source(s) {sorted(bad)}")
    if cfg.dumps.compress not in ("gzip", "none"):
        raise ValueError("dumps.compress must be 'gzip' or 'none'")
    if cfg.dumps.gzip_min_bytes < 0:
        raise ValueError("dumps.gzip_min_bytes must be >= 0")
    if cfg.dumps.after_upload not in ("delete", "keep"):
        raise ValueError("dumps.after_upload must be 'delete' or 'keep'")
    days = cfg.dumps.delete_after_days
    if isinstance(days, bool) or not isinstance(days, (int, float)) or not 0 <= days < math.inf:
        raise ValueError(f"dumps.delete_after_days must be a number >= 0, not {days!r}")
    if not isinstance(cfg.dumps.retry_refused, bool):
        raise ValueError(f"dumps.retry_refused must be true or false, not {cfg.dumps.retry_refused!r}")
    if cfg.join.sentry_api and not cfg.join.org:
        raise ValueError("join.sentry_api needs join.org")
