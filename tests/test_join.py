import os
import time
import unittest

from helpers import TempDirTest
from sentry_gpu_agent.join import Match, RecentXids, SidecarIndex, compose
from sentry_gpu_agent.xid import XidEvent

GPU = "GPU-a"


class SidecarIndexTest(TempDirTest):
    def sidecar(self, pod, user, pid=1, gpu=GPU, armed_at=900.0, token="0"):
        side = {"pid": pid, "armed_at": armed_at, "user": {"username": user}, "trace_id": "1" * 32}
        if gpu:
            side["gpu_uuid"] = gpu
        return self.put(f"{pod}/{pod}.{pid}.{int(armed_at)}-{token}.nvcudmp.json", side)

    def find(self, pids=(98765, 1), gpu=GPU, ts=1000.0, exclusive=True, **kw):
        ev = XidEvent(xid=31, source="kmsg", pid=max(pids, default=None), gpu_uuid=gpu, timestamp=ts)
        return SidecarIndex(self.dir).find_for_xid(ev, set(pids), exclusive, **kw)

    def test_pid_match_needs_the_same_gpu(self):
        self.sidecar("pod-a", "alice")
        self.sidecar("pod-b", "bob", gpu="GPU-b")
        self.sidecar("pod-c", "carol", gpu=None)
        for gpu, user in ((GPU, "alice"), ("GPU-b", "bob")):
            m = self.find(gpu=gpu)
            self.assertEqual((m.how, m.fields["user"]), ("pid", user))
        self.assertIsNone(self.find(gpu="GPU-z"))
        self.assertIsNone(self.find(gpu=None))

    def test_two_pods_with_the_same_pid_on_one_gpu_are_ambiguous(self):
        self.sidecar("pod-a", "alice")
        self.sidecar("pod-b", "bob")
        m = self.find()
        self.assertEqual((m.how, len(m.candidates), m.fields), ("ambiguous", 2, {}))

    def test_one_process_that_armed_twice_is_one_candidate(self):
        self.sidecar("pod-a", "alice", armed_at=800.0)
        self.sidecar("pod-a", "alice2", armed_at=900.0, token="1")
        self.assertEqual(self.find().fields["user"], "alice2")

    def test_sidecar_written_after_the_xid(self):
        self.sidecar("pod-a", "alice", armed_at=1500.0)
        self.assertIsNone(self.find())

    def test_leftover_of_an_earlier_process_with_the_same_pid_and_gpu(self):
        self.sidecar("old-pod", "alice", armed_at=900.0)
        self.assertIsNone(self.find(process_started=950.0))  # the Xid's process started after it was armed
        self.sidecar("new-pod", "bob", armed_at=960.0)
        self.assertEqual(self.find(process_started=950.0).fields["user"], "bob")
        self.assertEqual(self.find(process_started=961.5).fields["user"], "bob")  # clock slack

    def test_time_match_takes_the_one_live_sidecar(self):
        self.sidecar("n", "alice", pid=100)
        self.sidecar("n", "bob", pid=200)
        m = self.find(pids=(), exclusive=False, started=lambda pid: 500.0 if pid == 200 else None)
        self.assertEqual((m.how, m.fields["user"]), ("time", "bob"))
        self.assertIsNone(self.find(pids=(), exclusive=False))  # none known to be alive
        # The pid is alive, but as a newer process than the one that armed.
        self.assertIsNone(self.find(pids=(), exclusive=False, started=lambda pid: 950.0))
        m = self.find(pids=(), exclusive=False, started=lambda pid: 500.0)
        self.assertEqual((m.how, [c["pid"] for c in m.candidates]), ("ambiguous", [100, 200]))

    def test_time_match_allows_a_process_that_just_exited(self):
        self.sidecar("n", "alice", pid=100)
        self.assertEqual(self.find(pids=(), exclusive=False, last_seen=lambda pid: 997.0).how, "time")
        self.assertIsNone(self.find(pids=(), exclusive=False, last_seen=lambda pid: 990.0))

    def test_time_match_skips_processes_that_already_reported_a_dump(self):
        path = self.sidecar("n", "alice", pid=100).removesuffix(".json")
        for marker in (".uploading", ".sent", ".gz.uploading", ".gz.sent"):  # .gz: the driver compressed it
            with self.subTest(marker):
                with open(path + marker, "w"):
                    pass
                self.assertIsNone(self.find(pids=(), exclusive=False, started=lambda pid: 500.0))
                os.unlink(path + marker)

    def test_container_pid(self):
        self.sidecar("trainer-0", "alice", pid=7)
        self.assertEqual(self.find(pids=(98765, 7)).how, "pid")
        # Only the host pid is known: it may be the same process.
        self.assertEqual(self.find(pids=(98765,), exclusive=False, started=lambda pid: 500.0).how, "time")
        # Every pid is known, and 7 is not one of them: another process.
        self.assertIsNone(self.find(pids=(98765,), exclusive=True, started=lambda pid: 500.0))


class RecentXidsTest(unittest.TestCase):
    def setUp(self):
        self.now = time.time()
        self.recent = RecentXids()

    def add(self, eid, xid=31, pid=None, gpu="G", ago=5.0, pids=()):
        self.recent.add(XidEvent(xid=xid, source="nvml", pid=pid, gpu_uuid=gpu, timestamp=self.now - ago), eid, pids)

    def find(self, pid=None, gpu="G"):
        return self.recent.find(pid, gpu, self.now - 2, self.now, 30)

    def test_by_pid_and_gpu(self):
        self.add("a", pid=98765, ago=100, pids={98765, 1})
        self.add("b", pid=98766, gpu="H", pids={98766, 1})
        self.assertEqual((self.find(1).how, self.find(1).fields["event_id"]), ("pid", "a"))
        self.assertEqual(self.find(1, "H").fields["event_id"], "b")
        self.assertIsNone(self.find(1, "I"))
        self.assertIsNone(self.find(1, None))

    def test_by_time(self):
        self.add("old", xid=13, ago=900)
        self.add("a")
        self.assertEqual((self.find().how, self.find().fields["event_id"]), ("time", "a"))
        self.add("other gpu", gpu="H")
        self.assertEqual(self.find().how, "time")
        self.add("b", xid=43, ago=3)
        m = self.find()
        self.assertEqual((m.how, m.fields, [c["event_id"] for c in m.candidates]), ("ambiguous", {}, ["a", "b"]))

    def test_unreported_xids_without_a_pid_are_candidates_of_their_own(self):
        self.add(None)
        self.add(None, xid=43)
        self.assertEqual(self.find().how, "ambiguous")

    def test_one_process_and_follow_ons_are_one_candidate(self):
        self.add("c", xid=45, ago=2)
        self.assertEqual(self.find().fields["event_id"], "c")  # it is all there is
        self.add("a", xid=13, pid=5, ago=9)
        self.add("b", pid=5, ago=3)
        self.assertEqual((self.find().how, self.find().fields["event_id"]), ("time", "b"))


class ComposeTest(unittest.TestCase):
    SIDE = {"source": "sidecar"}
    API = {"source": "sentry_api"}

    def test_exact(self):
        join = compose([Match("pid", [self.SIDE], {"user": "jing", "tags": {"rank": "1"}}),
                        Match("pid", [self.API], {"user": "other", "trace_id": "t", "tags": {"sdk.event_id": "e"}})])
        self.assertEqual(join, {"user": "jing", "trace_id": "t",
                                "tags": {"rank": "1", "sdk.event_id": "e", "cuda.join": "pid"}})

    def test_any_part_by_time_says_time(self):
        join = compose([Match("pid", [self.SIDE]), Match("time", [self.API])])
        self.assertEqual(join["tags"]["cuda.join"], "time")

    def test_ambiguity_drops_time_matches_but_not_pid_matches(self):
        ambiguous = Match("ambiguous", [self.SIDE, self.SIDE])
        join = compose([ambiguous, Match("time", [self.API], {"user": "x"})])
        self.assertEqual(join, {"tags": {"cuda.join": "ambiguous"}, "cuda_join": {
            "result": "ambiguous", "candidates": [self.SIDE, self.SIDE, self.API]}})
        join = compose([Match("pid", [self.API], {"user": "x"}), ambiguous])
        self.assertEqual((join["user"], join["tags"]["cuda.join"]), ("x", "pid"))
        self.assertEqual(join["cuda_join"]["candidates"], [self.SIDE, self.SIDE])

    def test_nothing(self):
        self.assertEqual(compose([None, None]), {})
