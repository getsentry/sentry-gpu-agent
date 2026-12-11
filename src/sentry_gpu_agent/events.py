"""Build the Sentry events: one for an Xid, one for a CUDA coredump.

Xid events have one fingerprint per node and Xid, so the bad-node rule is an ordinary alert: "the
issue is seen by more than N users in 1 day". Their ``user`` is the job owner.
"""

from __future__ import annotations

import os
import platform
import time
from typing import Any, Optional

from . import __version__
from .dumpdir import pid_from_dump_name
from .join import Match
from .nvml import GpuInfo, Inventory
from .sidecar import sidecar_gpu_uuid, sidecar_job_tags, sidecar_option, sidecar_pid, sidecar_trace_id
from .xid import LEVEL_BY_CATEGORY, XidEvent

SDK = {"name": "sentry-gpu-agent", "version": __version__}


def iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ts)) + f".{int(ts % 1 * 1e6):06d}Z"


def render_fingerprint(template: list[str], values: dict[str, Any]) -> list[str]:
    out = []
    for part in template:
        try:
            out.append(part.format(**values))
        except (KeyError, IndexError):
            out.append(part)
    return out


def os_context() -> dict:
    ctx = {"type": "os", "name": platform.system()}
    if platform.system() == "Linux":
        ctx["kernel_version"] = platform.release()
    return ctx


def _trace(trace_id: str) -> dict:
    return {"type": "trace", "trace_id": trace_id, "span_id": os.urandom(8).hex()}


def xid_event(ev: XidEvent, node: str, environment: str, inventory: Optional[Inventory],
              fingerprint: list[str], process: Optional[dict] = None,
              join: Optional[dict] = None) -> dict:
    """``process`` is from :func:`procinfo.process_info`, ``join`` from :func:`join.compose`."""
    gpu: Optional[GpuInfo] = inventory.resolve(ev) if inventory else None
    driver = inventory.driver_version if inventory else None
    process = process or {}
    join = join or {}

    title = f"{ev.name} on node {node}"
    tags: dict[str, Any] = {
        "xid": str(ev.xid),
        "xid.name": ev.name,
        "xid.category": ev.category,
        "xid.source": ev.source,
        "node": node,
    }
    if ev.gpu_uuid:
        tags["gpu.uuid"] = ev.gpu_uuid
    if ev.pci_bus_id:
        tags["gpu.pci_bus_id"] = ev.pci_bus_id
    if gpu and gpu.name:
        tags["gpu.name"] = gpu.name
    if driver:
        tags["driver"] = driver
    if ev.pid is not None:
        tags["process.pid"] = str(ev.pid)
    pname = ev.process_name or process.get("name")
    if pname:
        tags["process.name"] = pname
    if ev.gpu_instance_id is not None:
        tags["gpu.mig_instance"] = str(ev.gpu_instance_id)
    job_env = process.get("job_env") or {}
    job_id = job_env.get("SLURM_JOB_ID") or job_env.get("TORCHELASTIC_RUN_ID") or job_env.get("JOB_ID")
    if job_id:
        tags["job.id"] = job_id
    rank = job_env.get("RANK") or job_env.get("SLURM_PROCID")
    if rank:
        tags["rank"] = rank
    if process.get("pod_uid"):
        tags["k8s.pod_uid"] = process["pod_uid"]
    tags.update(join.get("tags") or {})

    xid_ctx: dict[str, Any] = {
        "type": "xid", "xid": ev.xid, "name": ev.name, "category": ev.category, "source": ev.source,
        "message": ev.message,
    }
    for attr in ("fault_address", "fault_type", "access_type", "mmu_engine", "channel", "pid_source",
                 "kernel_time", "gpu_instance_id", "compute_instance_id"):
        v = getattr(ev, attr)
        if v is not None:
            xid_ctx[attr] = v
    if ev.other_pids:
        xid_ctx["other_pids"] = ev.other_pids
    if ev.details:
        xid_ctx["details"] = ev.details
    if ev.raw_lines:
        xid_ctx["kernel_log"] = ev.raw_lines[:20]

    contexts: dict[str, Any] = {"xid": xid_ctx, "os": os_context()}
    if gpu:
        contexts["gpu"] = gpu.context(driver, inventory.cuda_driver_version if inventory else None)
    elif ev.gpu_uuid or ev.pci_bus_id:
        contexts["gpu"] = {"type": "gpu", "vendor_name": "NVIDIA Corporation", "uuid": ev.gpu_uuid,
                           "pci_bus_id": ev.pci_bus_id, "driver_version": driver}
    if process:
        contexts["process"] = {k: v for k, v in process.items() if k not in ("job_env", "started")} | (
            {"job": job_env} if job_env else {})
    if join.get("trace_id"):
        contexts["trace"] = _trace(join["trace_id"])
    if join.get("sdk_event"):
        contexts["sdk_event"] = join["sdk_event"]
    if join.get("dump"):
        contexts["cuda_coredump"] = join["dump"]
    if join.get("cuda_join"):
        contexts["cuda_join"] = join["cuda_join"]

    values = {"node": node, "xid": ev.xid, "gpu_uuid": ev.gpu_uuid or "", "pci_bus_id": ev.pci_bus_id or "",
              "category": ev.category}
    event: dict[str, Any] = {
        "timestamp": iso(ev.timestamp),
        "platform": "other",
        "level": LEVEL_BY_CATEGORY.get(ev.category, "error"),
        "logger": "sentry-gpu-agent",
        "server_name": node,
        "environment": environment,
        "sdk": SDK,
        "exception": {"values": [{
            "type": f"Xid {ev.xid}",
            "value": title + (f": {ev.message}" if ev.message else ""),
            "mechanism": {"type": "nvidia_xid", "handled": False},
        }]},
        "tags": tags,
        "contexts": contexts,
        "fingerprint": render_fingerprint(fingerprint, values),
    }
    user = join.get("user") or _process_user(process, tags)
    if user:
        event["user"] = {"username": user}  # always this one field: each field counts users apart
    if join.get("release"):
        event["release"] = join["release"]
    return event


def _process_user(process: dict, tags: dict) -> Optional[str]:
    """Who to count when no join names the job's owner.

    Root, and container uids without a name, are the same on every job, so those count per job.
    """
    if process.get("user") and process.get("uid") != 0:
        return process["user"]
    if tags.get("job.id"):
        return f"job {tags['job.id']}"
    if process.get("pod_uid"):
        return f"pod {process['pod_uid']}"
    return process.get("user") or (f"uid {process['uid']}" if "uid" in process else None)


def dump_event(name: str, side: dict, *, event_id: str, size: int, upload_size: int, gzipped: bool, status: str,
               first_seen: float, finished: float, node: str, environment: str,
               inventory: Optional[Inventory], xid: Optional[Match], implied_xid: Optional[int]) -> dict:
    """The event for the dump file ``name``, with its sidecar ``side`` (``{}`` for none).

    Named as sentry-python names its own dump events, so that both uploaders' events group together.
    """
    pid = sidecar_pid(side) or pid_from_dump_name(name)
    gpu_uuid = sidecar_gpu_uuid(side)
    tags: dict[str, Any] = {str(k): str(v) for k, v in (side.get("tags") or {}).items()}
    tags.update(sidecar_job_tags(side))
    tags.update({"cuda.coredump": status, "node": node})
    if side.get("reason"):
        tags["cuda.coredump.armed"] = side["reason"]
    if side.get("previous_error_code") is not None:
        tags["cuda.previous_error_code"] = str(side["previous_error_code"])
    if pid is not None:
        tags["process.pid"] = str(pid)
    if gpu_uuid:
        tags["gpu.uuid"] = gpu_uuid
    contexts: dict[str, Any] = dict(side.get("contexts") or {})
    contexts.setdefault("os", os_context())
    contexts["cuda_coredump"] = {
        "file": name, "size": size, "upload_size": upload_size, "gzip": gzipped,
        "first_seen": iso(first_seen), "finished": iso(finished), "uploaded_by": "sentry-gpu-agent",
    }
    if inventory:
        if inventory.driver_version:
            tags.setdefault("driver", inventory.driver_version)
        gpu = inventory.by_uuid(gpu_uuid)
        if gpu:
            contexts.setdefault("gpu", gpu.context(inventory.driver_version, inventory.cuda_driver_version))
    trace_id = sidecar_trace_id(side)
    if trace_id:
        contexts["trace"] = _trace(trace_id)
    if xid is not None:
        tags["cuda.join"] = xid.how
        if xid.fields:
            contexts["xid"] = xid.fields
            tags["xid"] = str(xid.fields["xid"])
        else:
            contexts["cuda_join"] = {"result": "ambiguous", "candidates": xid.candidates}
    if implied_xid is not None and "xid" not in tags:
        tags.update({"cuda.xid": str(implied_xid), "cuda.xid_source": "inferred"})
    event: dict[str, Any] = {
        "event_id": event_id,
        "timestamp": iso(finished),
        "platform": side.get("platform") or "native",
        "level": "fatal",
        "logger": "sentry-gpu-agent",
        "server_name": sidecar_option(side, "server_name") or node,
        "environment": sidecar_option(side, "environment") or environment,
        "sdk": SDK,
        "exception": {"values": [{
            "type": "CUDACoredump",
            "value": f"Process {pid if pid is not None else '?'} aborted after writing a CUDA coredump",
            "mechanism": {"type": "cuda_coredump", "handled": False},
        }]},
        "tags": tags,
        "contexts": contexts,
        "fingerprint": ["cuda", "coredump"],
    }
    for key in ("release", "dist", "user", "fingerprint"):
        value = sidecar_option(side, key)
        if value:
            event[key] = value
    return event
