"""Kernel-log parsing against recorded lines (tests/fixtures/dmesg, real posts; see its README)."""

import os
import tempfile
import unittest

from helpers import FIXTURES
from sentry_gpu_agent import kmsg
from sentry_gpu_agent.xid import describe, normalize_pci


def load(name):
    with open(os.path.join(FIXTURES, "dmesg", name)) as f:
        return kmsg.parse_lines(f.readlines())


class NormalizePciTest(unittest.TestCase):
    def test_forms(self):
        self.assertEqual(normalize_pci("PCI:0000:3b:00"), "0000:3b:00")
        self.assertEqual(normalize_pci("00000000:3B:00.0"), "0000:3b:00")  # NVML
        self.assertEqual(normalize_pci("0000:03:00"), "0000:03:00")
        self.assertEqual(normalize_pci("03:00"), "0000:03:00")
        self.assertEqual(normalize_pci("PCI:0009:01:00"), "0009:01:00")
        self.assertIsNone(normalize_pci(None))


class Xid31Test(unittest.TestCase):
    def test_modern_lines(self):
        evs = load("xid31_modern.log")
        self.assertEqual([e.xid for e in evs], [31] * 9)
        b200 = evs[0]
        self.assertEqual(b200.pci_bus_id, "0000:3d:00")
        self.assertEqual((b200.pid, b200.process_name), (3323349, "python3"))
        self.assertEqual(b200.fault_address, "0xc210a4d1000")
        self.assertEqual((b200.fault_type, b200.access_type), ("FAULT_PDE", "ACCESS_TYPE_VIRT_WRITE"))
        self.assertEqual(b200.mmu_engine, "GRAPHICS GPC6 GPCCLIENT_T1_2")
        self.assertEqual(b200.channel, "00000004")
        self.assertEqual(b200.pid_source, "kmsg")
        self.assertIn("VLLM::Worker", [e.process_name for e in evs])
        self.assertIn("GPU-156b86ad-864c-d97d-4729-5c3405d88e76", [e.gpu_uuid for e in evs])

    def test_unrecognized_fault_and_missing_channel(self):
        unreal = [e for e in load("xid31_modern.log") if e.process_name == "UnrealEditor"]
        self.assertEqual([e.pid for e in unreal], [3745576, 190466])  # two faults, two events
        self.assertEqual(unreal[0].fault_type, "UNRECOGNIZED_FAULT")
        self.assertEqual(unreal[0].access_type, "UNRECOGNIZED_ACCESS_TYPE")
        self.assertIsNone(unreal[1].channel)
        self.assertEqual([e.fault_address for e in unreal], [None, None])

    def test_wrong_address_with_dumps_armed(self):
        off, armed = [e for e in load("rtx4060ti_590.log") if e.pid in (142420, 143608)]
        self.assertEqual(off.fault_address, "0x72c7da94d000")
        self.assertIn("faulted @ 0x72c7_da94d000", off.message)
        self.assertIsNone(armed.fault_address)
        self.assertNotIn("0x1813fd", armed.message)
        self.assertIn("0x1813fd_0046a4a6", armed.raw_lines[0])  # as the driver wrote it
        self.assertEqual(armed.mmu_engine, "GRAPHICS GPC0 UNRECOGNIZED_CLIENT")
        two = [armed.raw_lines[0], armed.raw_lines[0].replace("143608", "143609")]
        self.assertEqual([e.pid for e in kmsg.parse_lines(two)], [143608, 143609])  # still two faults

    def test_ch_style_and_relative_timestamps(self):
        evs = load("xid31_ch_style.log")
        self.assertEqual(len(evs), 5)
        self.assertEqual(evs[0].channel, "00000008")
        self.assertEqual(evs[1].access_type, "ACCESS_TYPE_VIRT_ATOMIC")
        self.assertEqual(evs[1].kernel_time, 3896.223804)
        self.assertEqual(evs[4].access_type, "ACCESS_TYPE_WRITE")
        self.assertIsNone(evs[4].kernel_time)  # "[  +0.001557]" is relative, not since boot

    def test_same_pid_on_two_gpus_is_two_events(self):
        evs = [e for e in load("xid31_ch_style.log") if e.pid == 223309]
        self.assertEqual([e.pci_bus_id for e in evs], ["0000:5e:00", "0000:86:00"])
        self.assertEqual(evs[1].gpu_uuid, "GPU-dad02651-39ac-0468-3861-94c893bc4829")
        self.assertIsNone(evs[0].gpu_uuid)

    def test_wrapped_fault_text(self):
        [ev] = load("xid31_wrapped.log")
        self.assertEqual(ev.fault_address, "0x0")
        self.assertEqual((ev.fault_type, ev.access_type), ("FAULT_PTE", "ACCESS_TYPE_VIRT_READ"))
        self.assertEqual(len(ev.raw_lines), 3)


class Xid13Test(unittest.TestCase):
    def test_seven_lines_one_event_pid_from_last_line(self):
        [ev] = load("xid13_block.log")
        self.assertEqual(ev.xid, 13)
        self.assertEqual((ev.pid, ev.process_name), (2218, "rpc-server"))
        self.assertEqual(ev.gpu_uuid, "GPU-f8da821f-e9aa-9436-2b31-8b78d536f308")
        self.assertEqual(ev.message, "Graphics SM Warp Exception on (GPC 0, TPC 0, SM 0): Out Of Range Address")
        self.assertEqual(len(ev.raw_lines), 7)
        self.assertEqual(ev.channel, "0000000c")
        self.assertIsNone(ev.fault_address)  # only Xid 31 carries an address

    def test_unknown_pid_lines_then_the_owner(self):
        [ev] = load("xid13_unknown_pid.log")
        self.assertEqual((ev.pid, ev.process_name), (13253, "llama-server"))
        self.assertEqual(ev.other_pids, [])
        self.assertEqual(ev.channel, "0008")  # "ChID 0008"

    def test_pid_without_name(self):
        [ev] = load("xid13_syslog.log")
        self.assertEqual(ev.pid, 538)
        self.assertIsNone(ev.process_name)
        self.assertIn("Illegal Instruction Encoding", ev.message)
        self.assertEqual(ev.gpu_uuid, "GPU-8a35fa6d-3e3c-ab21-659b-78fef4318cf5")

    def test_13_then_31_are_separate(self):
        evs = load("xid13_then_31.log")
        self.assertEqual([e.xid for e in evs], [13, 31])
        self.assertIsNone(evs[0].pid)
        self.assertEqual(evs[1].fault_address, "0x7142e6202000")


class OtherXidsTest(unittest.TestCase):
    def test_xid43(self):
        evs = load("xid43.log")
        self.assertEqual([e.pid for e in evs], [1045242, 1906858, 3188489, None])
        self.assertEqual(evs[2].pci_bus_id, "0009:01:00")
        self.assertEqual(evs[2].channel, "0b00000a")
        self.assertEqual(describe(43)[1], "application")

    def test_ecc(self):
        evs = load("hardware_ecc.log")
        self.assertEqual([e.xid for e in evs], [48, 63, 64])
        self.assertTrue(all(e.pid is None and e.process_name is None for e in evs))  # '<unknown>'
        self.assertTrue(all(e.category == "hardware" for e in evs))
        self.assertTrue(all(e.gpu_uuid == "GPU-2118e7da-363b-b866-9da6-7e0d8e40be2d" for e in evs))

    def test_xid79_and_glued_lines(self):
        evs = load("xid79.log")
        self.assertEqual([e.xid for e in evs], [79, 79, 79])
        self.assertEqual(evs[1].pid, 24953)
        self.assertEqual(evs[0].kernel_time, 20922.713885)

    def test_xid95_takes_the_channel_owner_not_kubelet(self):
        evs = load("xid94_95.log")
        self.assertEqual([e.xid for e in evs], [94, 95])
        self.assertEqual(evs[0].pid, 3780430)  # '<unknown>' first, then the channel owner
        self.assertEqual((evs[1].pid, evs[1].process_name), (2362883, "python"))
        self.assertEqual(evs[1].other_pids, [7101])

    def test_driver_and_gsp(self):
        evs = load("driver_gsp.log")
        self.assertEqual([e.xid for e in evs], [120, 119, 109, 74, 154])
        self.assertEqual(evs[3].gpu_uuid, "GPU-5fc0bcec-c2e1-38dc-8994-2a9f9f3b709e")  # Talos prefix
        self.assertEqual(evs[3].category, "hardware")

    def test_old_style(self):
        evs = load("old_style.log")
        self.assertEqual([e.xid for e in evs], [13, 31, 8, 16, 45])
        self.assertEqual(evs[0].details[-1], "Graphics Exception: ChID 0008, Class 0000a197, Offset 00000000, "
                                             "Data 00000000")
        self.assertIsNone(evs[1].fault_address)  # pre-R470 Xid 31 lines have no address
        self.assertEqual(evs[3].pci_bus_id, "0000:01:00")  # "(0000:01:00)" without "PCI:"
        self.assertEqual(evs[4].pid, 4761)  # printk caller id "[  T921]" in the prefix
        self.assertEqual(evs[4].gpu_uuid, "GPU-1b7dc474-13c3-3bf3-6fff-5b1a7fe54313")


class LiveAssemblerTest(unittest.TestCase):
    """The live path: lines arrive one by one, grouped by wall-clock gaps."""

    def test_group_window(self):
        with open(os.path.join(FIXTURES, "dmesg", "xid13_block.log")) as f:
            lines = [line for line in f if "NVRM" in line]
        asm = kmsg.Assembler(window=1.0)
        out = []
        for i, line in enumerate(lines):
            out += asm.feed(line, now=100.0 + i * 0.01)
        self.assertEqual(out, [])
        self.assertEqual(asm.flush(now=100.5), [])
        [ev] = asm.flush(now=101.2)
        self.assertEqual(ev.pid, 2218)

    def test_an_xid_that_never_pauses_is_still_reported(self):
        asm = kmsg.Assembler(window=1.0)
        line = "NVRM: Xid (PCI:0000:01:00): 74, NVLink: fatal error"
        done = [ev for i in range(120) for ev in asm.feed(line, now=i * 0.5)]
        self.assertEqual([len(ev.raw_lines) for ev in done], [50, 50])

    def test_same_xid_after_the_window_is_a_new_event(self):
        line = "NVRM: Xid (PCI:0000:01:00): 43, pid=1, name=a, channel 0x00000001"
        asm = kmsg.Assembler(window=1.0)
        asm.feed(line, now=0.0)
        done = asm.feed(line.replace("pid=1", "pid=2"), now=5.0)
        self.assertEqual([e.pid for e in done], [1])
        self.assertEqual([e.pid for e in asm.flush(force=True)], [2])

    def test_kmsg_record_format(self):
        ev = kmsg.parse_line("4,5871,7712081342,-;NVRM: Xid (PCI:0000:3b:00): 43, pid=9, name=x, Ch 00000008")
        self.assertEqual(ev.xid, 43)
        self.assertAlmostEqual(ev.kernel_time, 7712.081342)

    def test_a_truncated_log_file_is_read_from_its_start(self):
        with tempfile.NamedTemporaryFile("w+") as f:
            f.write("old\n" * 10)
            f.flush()
            lines = kmsg.follow_file(f.name)
            self.assertIsNone(next(lines))
            f.seek(0)
            f.truncate()
            f.write("new\n")
            f.flush()
            self.assertEqual(next(lines), "new\n")
