"""Shared fakes: a capturing transport, a fake /proc, and a fake pynvml."""

from __future__ import annotations

import concurrent.futures
import json
import os
import struct
import tempfile
import time
import types
import unittest
from typing import Optional

from sentry_gpu_agent.envelope import Attachment, SendError, new_event_id

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


class CapturingTransport:
    """Records each event and its attachments' bytes."""

    def __init__(self, fail: Optional[list[SendError]] = None):
        self.sent: list[tuple[dict, list[dict]]] = []
        self.fail = list(fail or [])
        self.dsns: list[Optional[str]] = []

    def check_key(self) -> bool:
        return True

    def send(self, event: dict, attachments: tuple[Attachment, ...] = (), dsn: Optional[str] = None) -> str:
        self.dsns.append(dsn)
        if self.fail:
            raise self.fail.pop(0)
        event.setdefault("event_id", new_event_id())
        atts = []
        for a in attachments:
            data = a.data
            if a.file:
                a.file.seek(0)
                data = a.file.read()
            atts.append({"filename": a.filename, "attachment_type": a.attachment_type,
                         "content_type": a.content_type, "data": data})
        self.sent.append((event, atts))
        return event["event_id"]


def make_proc(root: str, pid: int, name: str = "python3", uid: Optional[int] = None,
              cgroup: str = "0::/kubepods.slice/kubepods-pod1234abcd_5678_90ab_cdef_1234567890ab.slice/"
                            "cri-containerd-" + "a" * 64 + ".scope\n",
              environ: Optional[dict] = None, state: str = "S",
              ns_pids: Optional[list] = None, started: float = 500.0) -> str:
    d = os.path.join(root, str(pid))
    os.makedirs(d, exist_ok=True)
    uid = os.getuid() if uid is None else uid
    with open(os.path.join(d, "comm"), "w") as f:
        f.write(name + "\n")
    with open(os.path.join(d, "status"), "w") as f:
        f.write(f"Name:\t{name}\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n")
        f.write("NSpid:\t" + "\t".join(str(p) for p in (ns_pids or [pid])) + "\n")
    with open(os.path.join(d, "cgroup"), "w") as f:
        f.write(cgroup)
    with open(os.path.join(d, "stat"), "w") as f:
        f.write(f"{pid} ({name}) {state} " + "0 " * 18 + f"{int(started * os.sysconf('SC_CLK_TCK'))} 0\n")
    with open(os.path.join(root, "stat"), "w") as f:
        f.write("cpu 1 2 3\nbtime 0\n")
    env = environ if environ is not None else {"RANK": "3", "SLURM_JOB_ID": "991", "AWS_SECRET_ACCESS_KEY": "x"}
    with open(os.path.join(d, "environ"), "wb") as f:
        f.write(b"\0".join(f"{k}={v}".encode() for k, v in env.items()) + b"\0")
    return d


class FakeNvml(types.SimpleNamespace):
    """Just enough of pynvml for the agent: two GPUs, Xid events from a list, running processes."""

    nvmlEventTypeXidCriticalError = 8

    class NVMLError_Timeout(Exception):
        pass

    def __init__(self) -> None:
        super().__init__()
        self.gpus = [
            {"uuid": "GPU-aaaa", "pci": "00000000:3B:00.0", "name": "NVIDIA H100 80GB HBM3"},
            {"uuid": "GPU-bbbb", "pci": "00000000:86:00.0", "name": "NVIDIA H100 80GB HBM3"},
        ]
        self.events: list = []
        self.running: dict[int, list[int]] = {0: [], 1: []}

    def nvmlInit(self): pass
    def nvmlShutdown(self): pass
    def nvmlSystemGetDriverVersion(self): return "580.95.05"
    def nvmlSystemGetCudaDriverVersion_v2(self): return 13000
    def nvmlDeviceGetCount(self): return len(self.gpus)
    def nvmlDeviceGetHandleByIndex(self, i): return i
    def nvmlDeviceGetUUID(self, h): return self.gpus[h]["uuid"]
    def nvmlDeviceGetName(self, h): return self.gpus[h]["name"]
    def nvmlDeviceGetPciInfo(self, h): return types.SimpleNamespace(busId=self.gpus[h]["pci"].encode())
    def nvmlDeviceGetCudaComputeCapability(self, h): return (9, 0)
    def nvmlDeviceGetMemoryInfo(self, h): return types.SimpleNamespace(total=80 * 1024**3)
    def nvmlDeviceGetVbiosVersion(self, h): return "96.00.99.00.01"

    def nvmlDeviceGetSerial(self, h):
        raise RuntimeError("Not Supported")

    def nvmlEventSetCreate(self): return object()
    def nvmlEventSetFree(self, es): pass
    def nvmlDeviceRegisterEvents(self, h, t, es): pass

    def nvmlDeviceGetComputeRunningProcesses_v3(self, h):
        return [types.SimpleNamespace(pid=p) for p in self.running.get(h, [])]

    def event(self, gpu_index: int, xid: int):
        return types.SimpleNamespace(eventType=self.nvmlEventTypeXidCriticalError, eventData=xid,
                                     device=gpu_index, gpuInstanceId=0xFFFFFFFF,
                                     computeInstanceId=0xFFFFFFFF)


class InlineExecutor:
    """An executor that runs each call at submit time, so timing tests stay deterministic."""

    def submit(self, fn, *args, **kwargs):
        f: concurrent.futures.Future = concurrent.futures.Future()
        try:
            f.set_result(fn(*args, **kwargs))
        except BaseException as e:  # noqa: BLE001 - handed to the caller through the future
            f.set_exception(e)
        return f

    def shutdown(self, wait=True, cancel_futures=False):
        pass


class TempDirTest(unittest.TestCase):
    """A dump directory and a fake /proc."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.dir = os.path.join(self.root, "dumps")
        self.proc = os.path.join(self.root, "proc")
        os.makedirs(self.dir)
        os.makedirs(self.proc)

    def put(self, name, data, age=0.0):
        """Write a file into the dump directory, ``age`` seconds old."""
        path = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data if isinstance(data, bytes) else json.dumps(data).encode())
        t = time.time() - age
        os.utime(path, (t, t))
        return path


def cuda_dump(*exceptions: int, entry: int = 48) -> bytes:
    """A minimal CUDA coredump: an ELF with one SM table, holding one exception per SM."""
    table = b"".join(struct.pack("<III", i, 0, e).ljust(entry, b"\0") for i, e in enumerate(exceptions))
    header = struct.pack("<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01\x33", 4, 0xbe, 1, 0, 0, 64 + len(table),
                         0, 64, 0, 0, 64, 2, 0)
    null = bytes(64)
    sm = struct.pack("<IIQQQQIIQQ", 0, 0x8000000B, 0, 0, 64, len(table), 0, 0, 0, entry)
    return header + table + null + sm


# Each could crash the agent: what any pod can put in the dump directory.
BAD_SIDECARS = {
    "tags_list": b'{"tags": ["x"]}',
    "context_not_an_object": b'{"contexts": {"process": "x"}}',
    "options_list": b'{"options": ["dsn"]}',
    "user_string": b'{"user": "root"}',
    "top_level_list": b"[1, 2]",
    "truncated": b'{"pid": 12',
    "not_utf8": b'{"pid": "\xff\xfe"}',
    "nested_too_deep": b'{"a":' + b"[" * 200_000,
    "number_too_long": b'{"pid": ' + b"9" * 6000 + b"}",
    "too_big": b'{"a": "' + b"x" * (2 * 1024 * 1024) + b'"}',
}
# Usable, with single values of the wrong type: those are dropped, the rest is kept.
ODD_VALUES = {
    "pid": "²", "armed_at": 10**400, "gpu_uuid": ["GPU-aaaa"], "release": {"a": 1},
    "trace_id": 7, "fingerprint": "x", "server_name": "\ud800",
    "tags": {"process.pid": "٣", "job.id": ["x"], "gpu.uuid": 3},
    "contexts": {"process": {"pid": True}, "trace": {"trace_id": []}, "extra": "text", "gone": None},
    "options": {"release": 3, "dsn": []},
}
