import gzip
import io
import struct
import unittest

from helpers import cuda_dump
from sentry_gpu_agent.coredump import implied_xid


class ImpliedXidTest(unittest.TestCase):
    def test_exceptions(self):
        for exceptions, xid in (((0, 30, 30), 31), ((6,), 13), ((12,), 43),
                                ((14,), 31),  # illegal address: R580's name for an MMU fault
                                ((8,), 43), ((24,), 43),  # one crash: invalid PC on R580, PC overflow on R590
                                ((5,), None),  # out of range: shared memory gave 13, a stack overflow 43
                                ((26,), None), ((4,), None),  # illegal instruction: gave 43 and 31
                                ((7,), None),  # invalid address space: gave 13 and 31
                                ((10,), None),  # device illegal address: not measured
                                ((30, 12), None), ((14, 8), None),  # not which one
                                ((14, 30), 31), ((8, 24, 12), 43),
                                ((30, 26), 31), ((0, 0), None)):
            with self.subTest(exceptions):
                data = cuda_dump(*exceptions)
                self.assertEqual(implied_xid(io.BytesIO(data), False), xid)
                self.assertEqual(implied_xid(io.BytesIO(gzip.compress(data)), True), xid)

    def test_more_than_65280_sections(self):
        data = bytearray(cuda_dump(30))
        struct.pack_into("<H", data, 60, 0)  # e_shnum; the real count is the first section's size
        struct.pack_into("<Q", data, len(data) - 128 + 32, 2)
        self.assertEqual(implied_xid(io.BytesIO(data), False), 31)

    def test_hostile_or_broken_dumps_imply_nothing(self):
        data = cuda_dump(30)
        far = bytearray(data)
        struct.pack_into("<Q", far, 40, 1 << 62)
        for name, bad in {"empty": b"", "not_elf": b"x" * 500, "far_away_sections": bytes(far),
                          "old_driver": cuda_dump(30, entry=8)}.items():
            self.assertIsNone(implied_xid(io.BytesIO(bad), False), name)
        self.assertIsNone(implied_xid(io.BytesIO(b"not gzip"), True))
        for end in range(len(data) - 1):
            self.assertIsNone(implied_xid(io.BytesIO(data[:end]), False))
