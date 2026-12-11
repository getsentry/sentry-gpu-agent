"""NVML: GPU inventory, Xid events, and which processes ran on which GPU.

NVML's Xid event (``nvmlEventTypeXidCriticalError``) works in an unprivileged container, where the
kernel log is off limits. It carries the Xid number and the GPU, but no pid. To give an
NVML-only Xid a process anyway, we remember the compute processes seen on each GPU over the last
few seconds; if exactly one ran there, it's the likely owner (``pid_source=nvml_running_processes``).

``pynvml`` (package ``nvidia-ml-py``) is optional: without it, the agent runs on the kernel log alone.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from typing import Any, Callable, Optional

from .xid import XidEvent, normalize_pci

log = logging.getLogger(__name__)


@dataclasses.dataclass
class GpuInfo:
    index: int
    uuid: str
    pci_bus_id: str  # normalized dddd:bb:dd
    name: str = ""
    memory_total: Optional[int] = None
    compute_capability: Optional[str] = None
    vbios: Optional[str] = None
    serial: Optional[str] = None

    def context(self, driver: Optional[str], cuda_driver: Optional[str]) -> dict:
        ctx: dict[str, Any] = {
            "type": "gpu", "name": self.name, "vendor_name": "NVIDIA Corporation", "vendor_id": "0x10de",
            "uuid": self.uuid, "pci_bus_id": self.pci_bus_id, "index": self.index,
        }
        if driver:
            ctx["driver_version"] = driver
        if cuda_driver:
            ctx["cuda_driver_version"] = cuda_driver
        if self.memory_total is not None:
            ctx["memory_size"] = self.memory_total // (1024 * 1024)
        if self.compute_capability:
            ctx["compute_capability"] = self.compute_capability
        if self.vbios:
            ctx["vbios_version"] = self.vbios
        if self.serial:
            ctx["serial"] = self.serial
        return ctx


@dataclasses.dataclass
class Inventory:
    driver_version: Optional[str] = None
    cuda_driver_version: Optional[str] = None
    gpus: list[GpuInfo] = dataclasses.field(default_factory=list)

    def by_uuid(self, uuid: Optional[str]) -> Optional[GpuInfo]:
        return next((g for g in self.gpus if uuid and g.uuid == uuid), None)

    def by_pci(self, pci: Optional[str]) -> Optional[GpuInfo]:
        pci = normalize_pci(pci)
        return next((g for g in self.gpus if pci and g.pci_bus_id == pci), None)

    def resolve(self, ev: XidEvent) -> Optional[GpuInfo]:
        """Fill the event's UUID/PCI/index from the inventory; return the GPU if known."""
        gpu = self.by_uuid(ev.gpu_uuid) or self.by_pci(ev.pci_bus_id)
        if gpu:
            ev.gpu_uuid = ev.gpu_uuid or gpu.uuid
            ev.pci_bus_id = ev.pci_bus_id or gpu.pci_bus_id
            ev.gpu_index = gpu.index if ev.gpu_index is None else ev.gpu_index
        return gpu


def load_pynvml() -> Any:
    try:
        import pynvml  # type: ignore
    except ImportError:
        return None
    return pynvml


def _s(v: Any) -> Any:
    return v.decode() if isinstance(v, bytes) else v


def _try(f: Callable, *a: Any) -> Any:
    try:
        return _s(f(*a))
    except Exception:  # NVML raises NotSupported etc. per field; a missing fact is fine
        return None


def read_inventory(nvml: Any) -> Inventory:
    inv = Inventory(driver_version=_try(nvml.nvmlSystemGetDriverVersion))
    cuda = _try(nvml.nvmlSystemGetCudaDriverVersion_v2) or _try(nvml.nvmlSystemGetCudaDriverVersion)
    if isinstance(cuda, int):
        cuda = f"{cuda // 1000}.{(cuda % 1000) // 10}"
    inv.cuda_driver_version = cuda
    for i in range(nvml.nvmlDeviceGetCount()):
        h = _try(nvml.nvmlDeviceGetHandleByIndex, i)
        if h is None:
            log.warning("GPU %d: no answer; is it lost?", i)
            continue
        pci = _try(lambda: nvml.nvmlDeviceGetPciInfo(h).busId)
        cc = _try(nvml.nvmlDeviceGetCudaComputeCapability, h)
        mem = _try(lambda: nvml.nvmlDeviceGetMemoryInfo(h).total)
        inv.gpus.append(GpuInfo(
            index=i, uuid=_try(nvml.nvmlDeviceGetUUID, h) or f"index-{i}",
            pci_bus_id=normalize_pci(_s(pci)) or "", name=_try(nvml.nvmlDeviceGetName, h) or "",
            memory_total=mem, compute_capability=f"{cc[0]}.{cc[1]}" if cc else None,
            vbios=_try(nvml.nvmlDeviceGetVbiosVersion, h), serial=_try(nvml.nvmlDeviceGetSerial, h),
        ))
    return inv


class ProcessTracker:
    """Remember which pids ran compute work on which GPU recently."""

    def __init__(self, memory_seconds: float = 10.0):
        self.memory_seconds = memory_seconds
        self._seen: dict[str, dict[int, float]] = {}
        self._lock = threading.Lock()

    def observe(self, gpu_uuid: str, pids: list[int], now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            seen = self._seen.setdefault(gpu_uuid, {})
            for pid in pids:
                seen[pid] = now
            for pid, t in list(seen.items()):
                if now - t > self.memory_seconds:
                    del seen[pid]

    def last_seen(self, gpu_uuid: Optional[str], pid: int) -> Optional[float]:
        """When ``pid`` was last seen running on ``gpu_uuid``, if within ``memory_seconds``."""
        with self._lock:
            return self._seen.get(gpu_uuid or "", {}).get(pid)

    def candidates(self, gpu_uuid: Optional[str], at: Optional[float] = None) -> list[int]:
        at = time.time() if at is None else at
        with self._lock:
            seen = self._seen.get(gpu_uuid or "", {})
            return sorted(pid for pid, t in seen.items() if at - t <= self.memory_seconds)


class NvmlXidWatcher:
    """Wait for NVML Xid events in a thread and hand each one to ``emit``."""

    def __init__(self, nvml: Any, inventory: Inventory, emit: Callable[[XidEvent], None],
                 tracker: ProcessTracker, poll_seconds: float = 1.0,
                 alive: Optional[Callable[[int], bool]] = None):
        self.nvml = nvml
        self.inventory = inventory
        self.emit = emit
        self.tracker = tracker
        self.poll_seconds = poll_seconds
        self.alive = alive
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._handles: list[tuple[GpuInfo, Any]] = []

    def start(self) -> None:
        n = self.nvml
        self._es = n.nvmlEventSetCreate()
        for gpu in self.inventory.gpus:
            try:
                h = n.nvmlDeviceGetHandleByIndex(gpu.index)
                n.nvmlDeviceRegisterEvents(h, n.nvmlEventTypeXidCriticalError, self._es)
            except Exception as e:  # e.g. NotSupported on some vGPU setups
                log.warning("GPU %s: cannot register for Xid events: %s", gpu.uuid, e)
                continue
            self._handles.append((gpu, h))
        self._thread = threading.Thread(target=self._run, name="nvml-xid", daemon=True)
        self._thread.start()
        log.info("NVML: watching Xid events on %d GPU(s)", len(self._handles))

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        try:
            self.nvml.nvmlEventSetFree(self._es)
        except Exception:
            pass

    def poll_processes(self) -> None:
        n = self.nvml
        for gpu, h in self._handles:
            pids: list[int] = []
            for fn in ("nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetComputeRunningProcesses"):
                f = getattr(n, fn, None)
                if f is None:
                    continue
                try:
                    pids = [p.pid for p in f(h)]
                    break
                except Exception:
                    continue
            self.tracker.observe(gpu.uuid, pids)

    def _run(self) -> None:
        n = self.nvml
        timeout_ms = int(self.poll_seconds * 1000)
        while not self._stop.is_set():
            self.poll_processes()
            try:
                data = n.nvmlEventSetWait_v2(self._es, timeout_ms)
            except n.NVMLError_Timeout:
                continue
            except Exception as e:
                log.error("NVML event wait failed: %s", e)
                self._stop.wait(self.poll_seconds)
                continue
            now = time.time()
            ev = self.event_from_nvml(data, now)
            if ev is not None:
                self.emit(ev)

    def event_from_nvml(self, data: Any, now: float) -> Optional[XidEvent]:
        if not (data.eventType & self.nvml.nvmlEventTypeXidCriticalError):
            return None
        uuid = _try(self.nvml.nvmlDeviceGetUUID, data.device)
        ev = XidEvent(xid=int(data.eventData), source="nvml", timestamp=now, gpu_uuid=uuid)
        gi, ci = getattr(data, "gpuInstanceId", None), getattr(data, "computeInstanceId", None)
        # 0xFFFFFFFF means "not MIG".
        ev.gpu_instance_id = gi if gi not in (None, 0xFFFFFFFF) else None
        ev.compute_instance_id = ci if ci not in (None, 0xFFFFFFFF) else None
        self.inventory.resolve(ev)
        self.poll_processes()  # for processes younger than one poll interval
        cands = self.tracker.candidates(uuid, now)
        if len(cands) > 1 and self.alive is not None:
            # The faulting process is still alive when its Xid arrives; earlier jobs are gone.
            # (Without hostPID no pid is in /proc at all: keep the full list then.)
            live = [p for p in cands if self.alive(p)]
            cands = live or cands
        if len(cands) == 1:
            ev.pid = cands[0]
            ev.pid_source = "nvml_running_processes"
        return ev
