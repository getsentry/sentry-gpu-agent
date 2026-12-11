"""The Xid event model and a small catalog of the Xids worth naming.

The catalog follows NVIDIA's Xid table (docs.nvidia.com/deploy/xid-errors). ``category`` is our
own coarse split, used as a tag and for the event level:

- ``application``: usually caused by the user's kernel (13, 31, 43). The bad-node rule is what
  tells "one buggy job" from "one bad node" for these, because the Xid itself can't.
- ``hardware``: ECC, NVLink, fallen off the bus. One is already a reason to look at the node.
- ``driver``: firmware/GSP/driver faults.
- ``follow_on``: noise that follows another Xid (45: preemptive cleanup).
"""

from __future__ import annotations

import dataclasses
import time
from typing import Optional

# xid -> (name, category)
CATALOG: dict[int, tuple[str, str]] = {
    8: ("GPU stopped processing", "driver"),
    13: ("Graphics engine exception", "application"),
    31: ("GPU memory page fault", "application"),
    32: ("Invalid or corrupted push buffer stream", "driver"),
    38: ("Driver firmware error", "driver"),
    43: ("GPU stopped processing (application fault)", "application"),
    44: ("Graphics engine fault during context switch", "driver"),
    45: ("Preemptive cleanup, due to previous errors", "follow_on"),
    48: ("Double bit ECC error", "hardware"),
    61: ("Internal micro-controller breakpoint/warning", "driver"),
    62: ("Internal micro-controller halt", "driver"),
    63: ("ECC page retirement or row remapping recorded", "hardware"),
    64: ("ECC page retirement or row remapper recording failure", "hardware"),
    68: ("NVDEC0 exception", "driver"),
    69: ("Graphics engine class error", "application"),
    74: ("NVLink error", "hardware"),
    79: ("GPU has fallen off the bus", "hardware"),
    92: ("High single-bit ECC error rate", "hardware"),
    94: ("Contained ECC error", "hardware"),
    95: ("Uncontained ECC error", "hardware"),
    109: ("Context switch timeout", "driver"),
    119: ("GSP RPC timeout", "driver"),
    120: ("GSP error", "driver"),
    121: ("C2C link corrected error", "hardware"),
    140: ("Unrecovered ECC error", "hardware"),
    143: ("GPU initialization failure", "hardware"),
    154: ("GPU recovery action changed", "hardware"),
}

LEVEL_BY_CATEGORY = {
    "application": "error",
    "follow_on": "warning",
    "driver": "error",
    "hardware": "fatal",
    "unknown": "error",
}


def describe(xid: int) -> tuple[str, str]:
    """Return ``(name, category)`` for an Xid; unknown Xids are still reported."""
    return CATALOG.get(xid, (f"Xid {xid}", "unknown"))


def normalize_pci(raw: Optional[str]) -> Optional[str]:
    """Normalize a PCI address to ``dddd:bb:dd`` (lowercase, no function).

    The kernel log prints ``PCI:0000:3b:00`` (or ``0000:03:00``, or just ``03:00`` on very old
    drivers); NVML prints ``00000000:3B:00.0``. Both must map to the same key.
    """
    if not raw:
        return None
    s = raw.strip().lower()
    if s.startswith("pci:"):
        s = s[4:]
    if "." in s:
        s = s.split(".", 1)[0]
    parts = s.split(":")
    if len(parts) == 2:  # bus:device
        parts = ["0000"] + parts
    if len(parts) != 3:
        return s
    domain, bus, dev = parts
    domain = domain[-4:].rjust(4, "0")
    return f"{domain}:{bus.rjust(2, '0')}:{dev.rjust(2, '0')}"


@dataclasses.dataclass
class XidEvent:
    """One Xid, from the kernel log, NVML, or both merged."""

    xid: int
    source: str  # "kmsg", "nvml" or "kmsg+nvml"
    timestamp: float = dataclasses.field(default_factory=time.time)
    pci_bus_id: Optional[str] = None
    gpu_uuid: Optional[str] = None
    gpu_index: Optional[int] = None
    pid: Optional[int] = None
    process_name: Optional[str] = None
    pid_source: Optional[str] = None  # "kmsg" or "nvml_running_processes"
    other_pids: list[int] = dataclasses.field(default_factory=list)  # further pids on the same Xid
    message: str = ""  # text after "<xid>, pid=…, name=…," on the first line
    details: list[str] = dataclasses.field(default_factory=list)  # further lines of the same Xid
    fault_address: Optional[str] = None  # Xid 31 only: "0x7f1234560000"
    fault_type: Optional[str] = None  # e.g. FAULT_PDE
    access_type: Optional[str] = None  # e.g. ACCESS_TYPE_VIRT_READ
    mmu_engine: Optional[str] = None  # e.g. GRAPHICS GPCCLIENT_T1_0
    channel: Optional[str] = None
    kernel_time: Optional[float] = None  # seconds since boot, when the log line carried it
    raw_lines: list[str] = dataclasses.field(default_factory=list)
    gpu_instance_id: Optional[int] = None  # MIG, from NVML
    compute_instance_id: Optional[int] = None

    @property
    def name(self) -> str:
        return describe(self.xid)[0]

    @property
    def category(self) -> str:
        return describe(self.xid)[1]

    @property
    def gpu_key(self) -> Optional[str]:
        return self.gpu_uuid or self.pci_bus_id

    def absorb(self, other: "XidEvent") -> None:
        """Keep the text of another Xid of the same crash."""
        self.details += [f"Xid {other.xid}: {text}" for text in [other.message, *other.details]]
        self.raw_lines += other.raw_lines

    def merge_from(self, other: "XidEvent") -> None:
        """Fill fields this event lacks from ``other`` (the same Xid seen by another source)."""
        for f in dataclasses.fields(self):
            if f.name in ("source", "raw_lines", "details", "timestamp", "other_pids"):
                continue
            if getattr(self, f.name) in (None, "") and getattr(other, f.name) not in (None, ""):
                setattr(self, f.name, getattr(other, f.name))
        self.details += [d for d in other.details if d not in self.details]
        self.raw_lines += [r for r in other.raw_lines if r not in self.raw_lines]
        self.timestamp = min(self.timestamp, other.timestamp)
        sources = sorted(set(self.source.split("+")) | set(other.source.split("+")))
        self.source = "+".join(sources)
