"""What we can learn about a pid from ``/proc``: name, owner, container and job.

Only a fixed allowlist of environment variables is read (job and rank ids), never the whole
environment, because environments carry secrets. Everything is best effort: the process may be
gone, in another pid namespace, or owned by someone we can't inspect.
"""

from __future__ import annotations

import os
import pwd
import re
from typing import Optional

JOB_ENV_ALLOWLIST = (
    "SLURM_JOB_ID", "SLURM_PROCID", "TORCHELASTIC_RUN_ID", "RANK", "LOCAL_RANK", "WORLD_SIZE",
    "JOB_ID", "KUBERNETES_POD_NAME", "POD_NAME", "POD_NAMESPACE", "HOSTNAME", "SENTRY_RELEASE",
)

_POD_UID_RE = re.compile(r"pod([0-9a-f]{8}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{12})")
_CONTAINER_RE = re.compile(r"(?:cri-containerd-|docker-|crio-|containerd-)?([0-9a-f]{64})")


def process_info(pid: int, proc: str = "/proc") -> dict:
    """Return what /proc tells about ``pid``; an empty dict if the process is gone."""
    base = f"{proc}/{pid}"
    info: dict = {"pid": pid}
    try:
        with open(f"{base}/comm", errors="replace") as f:
            info["name"] = f.read().strip()
    except OSError:
        return {}
    try:
        with open(f"{base}/status", errors="replace") as f:
            for line in f:
                if line.startswith("Uid:"):
                    uid = int(line.split()[1])
                    info["uid"] = uid
                    try:
                        info["user"] = pwd.getpwuid(uid).pw_name
                    except KeyError:
                        pass
                elif line.startswith("NSpid:"):
                    # Outermost namespace first: the kernel log has the first, a container's SDK the last.
                    info["ns_pids"] = [int(x) for x in line.split()[1:] if x.isdigit()]
    except OSError:
        pass
    try:
        with open(f"{base}/cgroup") as f:
            cgroup = f.read()
        info.update(parse_cgroup(cgroup))
    except OSError:
        pass
    started = start_time(pid, proc)
    if started is not None:
        info["started"] = started
    env = read_job_env(pid, proc)
    if env:
        info["job_env"] = env
    return info


def parse_cgroup(text: str) -> dict:
    """Pull the Kubernetes pod UID and container id out of /proc/<pid>/cgroup."""
    out: dict = {}
    for line in text.splitlines():
        path = line.split(":", 2)[-1]
        m = _POD_UID_RE.search(path)
        if m and "pod_uid" not in out:
            out["pod_uid"] = m.group(1).replace("_", "-")
        tail = path.rstrip("/").rsplit("/", 1)[-1]
        c = _CONTAINER_RE.search(tail)
        if c and "container_id" not in out:
            out["container_id"] = c.group(1)
        if path not in ("/", "") and "cgroup" not in out:
            out["cgroup"] = path
    return out


def read_job_env(pid: int, proc: str = "/proc") -> dict:
    try:
        with open(f"{proc}/{pid}/environ", "rb") as f:
            raw = f.read()
    except OSError:
        return {}
    env = {}
    for entry in raw.split(b"\0"):
        key, sep, value = entry.partition(b"=")
        if sep and key.decode(errors="replace") in JOB_ENV_ALLOWLIST:
            env[key.decode()] = value.decode(errors="replace")[:200]
    return env


def start_time(pid: int, proc: str = "/proc") -> Optional[float]:
    """When ``pid`` started; None when it isn't running."""
    try:
        with open(f"{proc}/{pid}/stat", errors="replace") as f:
            fields = f.read().rsplit(")", 1)[-1].split()  # starting at field 3, the state
        with open(f"{proc}/stat") as f:
            boot = next(float(line.split()[1]) for line in f if line.startswith("btime "))
        return None if fields[0] in ("Z", "X") else boot + int(fields[19]) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def pid_alive(pid: int, proc: str = "/proc") -> bool:
    return start_time(pid, proc) is not None


def pid_aliases(pid: Optional[int], info: dict) -> tuple[set[int], bool]:
    """Every pid this process is known by, and whether that list is complete.

    Complete means /proc gave its NSpid line, so a pid outside the set is certainly another
    process. Without it (the process was gone before we looked) a different pid may just be the
    same process seen from inside its container.
    """
    pids = {pid} if pid is not None else set()
    ns = info.get("ns_pids") or []
    pids.update(ns)
    return pids, bool(ns) and pid is not None
