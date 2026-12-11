"""The pipeline: sources → merge window → joins → sends, with fake NVML, /proc and transport."""

import json
import os
import threading
import time
from unittest import mock

from helpers import (BAD_SIDECARS, FIXTURES, ODD_VALUES, CapturingTransport, FakeNvml, InlineExecutor, TempDirTest,
                     make_proc)
from sentry_gpu_agent import kmsg
from sentry_gpu_agent.agent import Agent
from sentry_gpu_agent.config import Config
from sentry_gpu_agent.dumps import DumpWatcher
from sentry_gpu_agent.envelope import KeyRefused, SendError
from sentry_gpu_agent.join import Match
from sentry_gpu_agent.lookup import LookupFailed
from sentry_gpu_agent.nvml import NvmlXidWatcher

XID31 = ("[ 7712.081342] NVRM: Xid (PCI:0000:3b:00): 31, pid=4242, name=python3, Ch 00000008, "
         "intr 00000000. MMU Fault: ENGINE GRAPHICS GPCCLIENT_T1_0 faulted @ 0x7f12_34560000. "
         "Fault is of type FAULT_PDE ACCESS_TYPE_VIRT_READ")


class AgentTestBase(TempDirTest):
    def setUp(self):
        super().setUp()
        self.cfg = Config(dsn="http://k@127.0.0.1:1/3", node_name="gpu-node-7", environment="prod")
        self.cfg.dumps.directory = self.dir
        self.tr = CapturingTransport()
        self.nv = FakeNvml()
        self.agent = Agent(self.cfg, transport=self.tr, dumps_transport=self.tr, nvml=self.nv, proc=self.proc)
        self.agent.init_nvml()
        self.threads = (self.agent.lookup_executor, self.agent.send_executor)
        self.agent.lookup_executor = self.agent.send_executor = InlineExecutor()
        self.watcher = NvmlXidWatcher(self.nv, self.agent.inventory, self.agent.submit, self.agent.tracker)
        self.watcher._handles = [(g, g.index) for g in self.agent.inventory.gpus]

    def nvml_xid(self, gpu, xid, now):
        self.agent.submit(self.watcher.event_from_nvml(self.nv.event(gpu, xid), now))

    def kmsg_xid(self, now=1000.0, pid=4242, xid=31):
        line = XID31.replace("pid=4242", f"pid={pid}").replace(": 31,", f": {xid},")
        self.agent.submit(kmsg.parse_line(line, now))

    def events(self):
        return [e for e, _ in self.tr.sent]

    def one_event(self, at=1010.0):
        self.agent.step(now=at)
        [ev] = self.events()
        return ev

    def step_until(self, cond, now, limit=5.0):
        end = time.monotonic() + limit
        while not cond() and time.monotonic() < end:
            self.agent.step(now=now)
            time.sleep(0.005)
        self.assertTrue(cond())


class PipelineTest(AgentTestBase):
    def test_nvml_xid_gets_its_process_and_facts(self):
        make_proc(self.proc, 4242)
        self.nv.running[0] = [4242]
        self.watcher.poll_processes()
        self.nv.running[0] = []  # it died right after the fault
        self.nvml_xid(0, 31, now=1000.0)
        ev = self.one_event()
        self.assertEqual((ev["fingerprint"], ev["level"]), (["gpu-xid", "gpu-node-7", "31"], "error"))
        t = ev["tags"]
        self.assertEqual((t["xid"], t["xid.category"], t["xid.source"]), ("31", "application", "nvml"))
        self.assertEqual((t["gpu.uuid"], t["gpu.pci_bus_id"], t["driver"]), ("GPU-aaaa", "0000:3b:00", "580.95.05"))
        self.assertEqual((t["process.pid"], t["job.id"], t["rank"]), ("4242", "991", "3"))
        self.assertEqual(t["k8s.pod_uid"], "1234abcd-5678-90ab-cdef-1234567890ab")
        self.assertEqual(ev["contexts"]["gpu"]["compute_capability"], "9.0")
        self.assertNotIn("AWS_SECRET_ACCESS_KEY", json.dumps(ev))

    def test_two_processes_on_the_gpu_means_no_pid(self):
        self.nv.running[0] = [1, 2]
        self.nvml_xid(0, 13, now=1000.0)
        self.assertNotIn("process.pid", self.one_event()["tags"])

    def test_earlier_dead_job_on_the_gpu_is_ignored(self):
        self.watcher.alive = lambda pid: pid == 200
        self.nv.running[0] = [100]
        self.watcher.poll_processes()
        self.nv.running[0] = [200]
        self.nvml_xid(0, 31, now=1000.0)
        self.assertEqual(self.one_event()["tags"]["process.pid"], "200")

    def test_kernel_log_line_two_seconds_late_still_merges(self):
        self.nvml_xid(0, 31, now=1000.0)
        self.agent.step(now=1003.0)
        self.assertEqual(self.events(), [])
        make_proc(self.proc, 4242)
        self.kmsg_xid(now=1003.2)  # logged at 1002, held back for the group window
        self.agent.step(now=1003.2)
        ev = self.one_event()
        self.assertEqual(ev["tags"]["xid.source"], "kmsg+nvml")
        self.assertEqual((ev["tags"]["process.pid"], ev["tags"]["job.id"]), ("4242", "991"))
        x = ev["contexts"]["xid"]
        self.assertEqual((x["fault_address"], x["kernel_log"]), ("0x7f1234560000", [XID31]))

    def test_other_gpu_or_other_xid_does_not_merge(self):
        self.nvml_xid(1, 31, now=1000.0)
        self.kmsg_xid(now=1000.1)  # GPU 0
        self.nvml_xid(0, 43, now=1000.2)
        self.agent.step(now=1010)
        self.assertEqual(sorted((e["tags"]["gpu.uuid"], e["tags"]["xid"]) for e in self.events()),
                         [("GPU-aaaa", "31"), ("GPU-aaaa", "43"), ("GPU-bbbb", "31")])

    def test_xid_choice(self):
        for only, ignore, reported in (([], [], ["13", "31", "43"]), ([31, 13], [], ["13", "31"]),
                                       ([], [43], ["13", "31"])):
            self.tr.sent.clear()
            self.cfg.xid.only, self.cfg.xid.ignore = only, ignore
            for xid in (13, 31, 43):
                self.nvml_xid(0, xid, now=1000.0)
            self.agent.step(now=1010)
            self.assertEqual([e["tags"]["xid"] for e in self.events()], reported)

    def test_a_filtered_xid_still_joins_its_dump(self):
        self.cfg.xid.ignore = [31]
        now = time.time()
        self.nvml_xid(0, 31, now=now)
        self.kmsg_xid(now=now)
        self.agent.step(now=now)
        with self.assertLogs("sentry_gpu_agent.agent", "DEBUG") as logs:
            self.agent.step(now=now + 5)
        self.assertEqual((self.events(), len(logs.output)), ([], 1))
        m = self.agent.recent.find(4242, "GPU-aaaa", now, now, 30)
        self.assertEqual((m.how, m.fields["xid"], "event_id" in m.fields), ("pid", 31, False))

    def test_level_override(self):
        self.cfg.xid.levels = {31: "warning"}
        self.kmsg_xid()
        self.assertEqual(self.one_event()["level"], "warning")

    def test_hardware_xid_is_fatal(self):
        self.agent.submit(kmsg.parse_line("NVRM: Xid (PCI:0000:86:00): 79, pid='<unknown>', name=<unknown>, "
                                          "GPU has fallen off the bus.", 1000.0))
        ev = self.one_event()
        self.assertEqual((ev["level"], ev["tags"]["gpu.uuid"]), ("fatal", "GPU-bbbb"))

    def test_custom_fingerprint(self):
        self.cfg.xid.fingerprint = ["gpu-xid", "{node}", "{gpu_uuid}", "{xid}"]
        self.kmsg_xid()
        self.assertEqual(self.one_event()["fingerprint"], ["gpu-xid", "gpu-node-7", "GPU-aaaa", "31"])

    def test_a_lost_gpu_does_not_hide_the_others(self):
        self.nv.nvmlDeviceGetHandleByIndex = lambda i: i if i else 1 // 0
        self.agent.init_nvml()
        self.assertEqual([g.uuid for g in self.agent.inventory.gpus], ["GPU-bbbb"])

    def test_waiting_xids_are_limited(self):
        with mock.patch("sentry_gpu_agent.agent.MAX_PENDING", 2), self.assertLogs(level="ERROR"):
            for pid in (1, 2, 3):
                self.kmsg_xid(pid=pid)
            self.agent.step(now=1010.0)
        self.assertEqual(len(self.events()), 2)

    def test_a_process_name_cut_inside_a_character(self):
        with open(make_proc(self.proc, 4242) + "/comm", "wb") as f:
            f.write("訓練".encode()[:-1])
        self.kmsg_xid()
        self.assertEqual(self.one_event()["contexts"]["process"]["name"], "訓\ufffd")

    def test_without_nvml_the_kernel_log_still_works(self):
        self.agent.nvml = self.agent.inventory = None
        self.kmsg_xid()
        self.assertEqual(self.one_event(at=1000.0)["tags"]["gpu.pci_bus_id"], "0000:3b:00")


class SameCrashTest(AgentTestBase):
    """Xid 13 lines with no pid next to the Xid of the same crash."""

    LINE13 = "NVRM: Xid (PCI:0000:3b:00): 13, Graphics SM Warp Exception on (GPC 1, TPC 0, SM 0): MMU Fault"

    def replay(self, **xid_config):
        self.tr.sent.clear()
        for key, value in xid_config.items():
            setattr(self.cfg.xid, key, value)
        with open(os.path.join(FIXTURES, "dmesg", "rtx4060ti_590.log")) as f:
            for ev in kmsg.parse_lines(f.readlines()):
                self.agent.submit(ev)
                self.agent.step(now=ev.timestamp + 1.25)
        self.agent.step(now=ev.timestamp + 10)
        return [(e["tags"]["xid"], e["tags"].get("process.pid")) for e in self.events()]

    def test_real_lines_one_event_per_crash(self):
        self.assertEqual(self.replay(), [("31", "141701"), ("31", "142420"), ("13", "142945"), ("43", "143329"),
                                         ("31", "143608"), ("13", None)])
        xids = [e["contexts"]["xid"] for e in self.events()]
        self.assertIn("Xid 13: Graphics SM Warp Exception on (GPC 1, TPC 0, SM 0): PC Overflow", xids[3]["details"])
        self.assertIn("PC Overflow", " ".join(xids[3]["kernel_log"]))
        self.assertNotIn("details", xids[1])
        self.assertEqual([x.get("fault_address") for x in xids],
                         [None, "0x72c7da94d000", None, None, None, None])

    def test_filters(self):
        self.assertEqual(self.replay(only=[13]),
                         [("13", None), ("13", "142945"), ("13", None), ("13", None), ("13", None)])
        self.assertEqual(self.replay(only=[], ignore=[13]),
                         [("31", "141701"), ("31", "142420"), ("43", "143329"), ("31", "143608")])
        self.replay(ignore=[], levels={13: "info", 43: "warning"})
        self.assertEqual([e["level"] for e in self.events()],
                         ["error", "error", "info", "warning", "error", "info"])

    def test_waits_for_the_other_xid(self):
        self.agent.nvml = None  # nothing else is merged then
        self.agent.submit(kmsg.parse_line(self.LINE13, 1000.0))
        self.agent.step(now=1001.25)
        self.assertEqual(self.events(), [])
        self.kmsg_xid(now=1001.9)
        self.assertEqual(self.one_event(at=1003.2)["tags"]["xid"], "31")

    def test_nvml_has_the_other_xid_first(self):
        self.nvml_xid(0, 31, now=1000.0)
        self.agent.submit(kmsg.parse_line(self.LINE13, 1000.1))
        self.kmsg_xid(now=1000.2)
        self.agent.step(now=1000.2)
        ev = self.one_event()
        self.assertEqual((ev["tags"]["xid"], ev["tags"]["xid.source"]), ("31", "kmsg+nvml"))
        self.assertIn("Xid 13", ev["contexts"]["xid"]["details"][0])

    def test_kept_apart(self):
        for line, at in ((self.LINE13.replace("3b", "5e"), 1000.0),  # another GPU
                         (self.LINE13, 1002.5),  # too late
                         (self.LINE13.replace("13, ", "13, pid=7, name=x, "), 1000.0)):
            self.tr.sent.clear()
            self.kmsg_xid(now=1000.0)
            self.agent.submit(kmsg.parse_line(line, at))
            self.agent.step(now=1000.0)
            self.agent.step(now=1010.0)
            self.assertEqual(sorted(e["tags"]["xid"] for e in self.events()), ["13", "31"])


class UserTest(AgentTestBase):
    """The bad-node alert counts users: one person is one user, however the Xid was joined."""

    def user(self, joined=None, **proc):
        self.tr.sent.clear()
        make_proc(self.proc, 4242, **proc)
        if joined:
            self.put("n.4242.1-a.nvcudmp.json", {"pid": 4242, "gpu_uuid": "GPU-aaaa", "armed_at": 900.0, "user": joined})
        with mock.patch("pwd.getpwuid", lambda uid: mock.Mock(pw_name={0: "root", 1000: "jing"}[uid])):
            self.kmsg_xid()
            return self.one_event().get("user")

    def test_linked_and_not(self):
        self.assertEqual(self.user(uid=1000), {"username": "jing"})
        self.assertEqual(self.user(uid=1000, joined={"id": 7, "username": "jing"}), {"username": "jing"})

    def test_root_and_unnamed_uids_count_per_job(self):
        env = {"SLURM_JOB_ID": "991"}
        self.assertEqual(self.user(uid=0, environ=env), {"username": "job 991"})
        self.assertEqual(self.user(uid=54321, environ=env), {"username": "job 991"})
        self.assertEqual(self.user(uid=0, environ={}), {"username": "pod 1234abcd-5678-90ab-cdef-1234567890ab"})
        self.assertEqual(self.user(uid=0, environ={}, cgroup="0::/\n"), {"username": "root"})

    def test_off(self):
        self.cfg.xid.user_from_process = False
        self.assertIsNone(self.user(uid=1000))


class JoinTest(AgentTestBase):
    def api(self, answers):
        """Answer each lookup with the next answer (an exception is raised); remember the calls."""
        calls = []

        class Lookup:
            def query(self, ev, before, after, **kw):
                calls.append(kw)
                answer = answers[min(len(calls), len(answers)) - 1]
                if isinstance(answer, Exception):
                    raise answer
                return answer

        self.agent.lookup = Lookup()
        self.cfg.join.wait_seconds, self.cfg.join.poll_seconds = 10, 5
        return calls

    HIT = Match("pid", [], {"sdk_event": {"event_id": "s" * 32}, "trace_id": "d" * 32,
                            "tags": {"sdk.event_id": "s" * 32}})

    def test_sidecar_join_puts_the_xid_in_the_sdk_trace(self):
        self.put("gpu-node-7.4242.nvcudmp.json", {
            "pid": 4242, "gpu_uuid": "GPU-aaaa", "armed_at": 900.0, "trace_id": "c" * 32, "user": {"id": "jing"},
            "options": {"release": "trainer@2"}, "tags": {"job.id": "777", "rank": "5", "secret": "x"}})
        self.kmsg_xid()
        ev = self.one_event()
        self.assertEqual(ev["contexts"]["trace"]["trace_id"], "c" * 32)
        self.assertEqual((ev["user"], ev["release"]), ({"username": "jing"}, "trainer@2"))
        self.assertEqual((ev["tags"]["job.id"], ev["tags"]["rank"], ev["tags"]["cuda.join"]), ("777", "5", "pid"))
        self.assertNotIn("secret", ev["tags"])

    def test_a_restarted_process_is_not_joined_to_the_earlier_one_s_sidecar(self):
        make_proc(self.proc, 4242, started=950.0)
        self.put("old.4242.nvcudmp.json", {"pid": 4242, "gpu_uuid": "GPU-aaaa", "armed_at": 900.0, "user": {"id": "jing"}})
        self.kmsg_xid()
        self.assertNotIn("cuda.join", self.one_event()["tags"])

    def test_api_join_polls_until_a_pid_match(self):
        calls = self.api([None, self.HIT])
        make_proc(self.proc, 4242, ns_pids=[4242, 7], environ={"HOSTNAME": "trainer-0"})
        self.kmsg_xid()
        self.agent.step(now=1003.5)
        self.agent.step(now=1005.0)  # before the next poll
        self.assertEqual((len(calls), self.events()), (1, []))
        ev = self.one_event(at=1008.6)
        self.assertEqual((calls[0]["pids"], calls[0]["exclusive"], calls[0]["host"]), ({4242, 7}, True, "trainer-0"))
        self.assertEqual([c["allow_time"] for c in calls], [False, True])
        self.assertEqual((ev["contexts"]["sdk_event"]["event_id"], ev["tags"]["cuda.join"]), ("s" * 32, "pid"))

    def test_api_join_polls_twice_even_when_the_wait_is_short(self):
        calls = self.api([None, Match("time", [], {"tags": {"sdk.event_id": "t"}})])
        self.cfg.join.wait_seconds = 1
        self.kmsg_xid()
        self.agent.step(now=1003.5)
        self.assertEqual(self.one_event(at=1008.6)["tags"]["cuda.join"], "time")
        self.assertEqual(len(calls), 2)

    def test_api_join_gives_up_after_the_wait(self):
        self.api([None])
        self.kmsg_xid()
        for t in (1003.5, 1008.6):
            self.agent.step(now=t)
        self.assertEqual(self.events(), [])
        self.assertNotIn("cuda.join", self.one_event(at=1011.0)["tags"])

    def test_a_failed_lookup_is_not_an_answer(self):
        self.api([LookupFailed("timed out")])
        self.kmsg_xid()
        for t in (1003.5, 1008.6, 1013.7):
            self.agent.step(now=t)
        self.assertEqual(self.events(), [])
        self.one_event(at=1021.0)  # the cap: 10 s, and two more polls

    def test_a_hanging_lookup_holds_back_its_own_xid_only(self):
        release = threading.Event()
        self.addCleanup(release.set)

        class Lookup:
            def query(self, ev, before, after, **kw):
                if ev.xid == 31:
                    release.wait(10)
                return JoinTest.HIT

        self.agent.lookup, self.agent.lookup_executor = Lookup(), self.threads[0]
        self.cfg.join.wait_seconds, self.cfg.join.poll_seconds = 10, 5
        self.kmsg_xid()
        self.kmsg_xid(pid=4243, xid=43)
        self.step_until(self.events, now=1003.5)
        self.assertEqual([e["tags"]["xid"] for e in self.events()], ["43"])
        with self.assertLogs("sentry_gpu_agent.agent", "WARNING"):
            self.agent.step(now=1021.0)  # the cap: sent without its join
        self.assertEqual([e["tags"]["xid"] for e in self.events()], ["43", "31"])
        self.assertNotIn("sdk_event", self.events()[1]["contexts"])


class FailureTest(AgentTestBase):
    def test_a_dump_waits_until_relay_knows_the_key(self):
        path = self.put("a.1.nvcudmp", b"dump")
        self.cfg.dumps.state_file = os.path.join(self.root, "state.json")
        watcher = DumpWatcher(self.cfg.dumps, "gpu-node-7", "prod", self.agent.send_dump, proc=self.proc,
                              check_key=self.agent.check_dump_key)
        with mock.patch.object(self.tr, "check_key", side_effect=SendError("HTTP 503", True)):
            watcher.tick(now=0)
            watcher.tick(now=5)
        self.assertEqual((self.tr.sent, os.path.exists(path)), ([], True))
        watcher.tick(now=20)
        watcher.tick(now=40)
        self.assertEqual((len(self.tr.sent), os.path.exists(path)), (1, False))

    def test_a_dump_is_sent_once_and_kept_when_relay_cannot_tell(self):
        path = self.put("a.1.nvcudmp", b"dump")
        self.cfg.dumps.state_file = os.path.join(self.root, "state.json")
        with mock.patch.object(self.tr, "check_key", return_value=False):
            for start in (0, 100):  # a restart
                watcher = DumpWatcher(self.cfg.dumps, "gpu-node-7", "prod", self.agent.send_dump, proc=self.proc,
                                      check_key=self.agent.check_dump_key)
                for t in (0, 5, 50):
                    watcher.tick(now=start + t)
        self.assertEqual((len(self.tr.sent), os.path.exists(path), os.path.exists(path + ".sent")), (1, True, True))
        watcher.delete_old(time.time() + 8 * 86400)
        self.assertFalse(os.path.exists(path))

    def test_xids_wait_until_the_key_is_accepted(self):
        checks = mock.Mock(side_effect=KeyRefused("HTTP 403", False))
        self.tr.check_key = checks
        self.kmsg_xid()
        self.kmsg_xid(pid=4243, xid=43)
        with self.assertLogs("sentry_gpu_agent.agent", "ERROR"):
            for t in (1003.5, 1004.0, 1005.0):
                self.agent.step(now=t)
        self.assertEqual((self.events(), len(self.agent._pending), checks.call_count), ([], 2, 1))
        checks.side_effect = None
        for t in (1065.0, 1065.5):
            self.agent.step(now=t)
        self.assertEqual((sorted(e["tags"]["xid"] for e in self.events()), checks.call_count), (["31", "43"], 2))

    def test_send_retry_keeps_the_event_id(self):
        ids = []
        real = self.tr.send

        def send(event, *a):
            ids.append(event.setdefault("event_id", f"{len(ids):032}"))
            return real(event, *a)

        self.tr.send, self.tr.fail = send, [SendError("down", True)]
        self.kmsg_xid()
        self.agent.step(now=1003.5)
        self.agent.step(now=1005.0)  # backs off for 2 s
        self.assertEqual(self.events(), [])
        self.one_event(at=1005.6)
        self.assertEqual(ids, [ids[0]] * 2)
        self.assertEqual(self.agent.sent[0][1], ids[0])

    def test_permanent_failure_is_dropped(self):
        self.tr.fail = [SendError("HTTP 400", False)]
        self.kmsg_xid()
        for t in (1003.5, 1100.0):
            self.agent.step(now=t)
        self.assertEqual((self.events(), self.agent._pending), ([], []))

    def test_a_hanging_relay_holds_back_its_own_xid_only(self):
        release = threading.Event()
        self.addCleanup(release.set)
        real = self.tr.send

        def send(event, *a):
            if event["tags"]["xid"] == "31":
                release.wait(10)
            return real(event, *a)

        self.tr.send, self.agent.send_executor = send, self.threads[1]
        self.kmsg_xid()
        self.agent.step(now=1003.5)
        self.kmsg_xid(now=1004.0, pid=4243, xid=43)
        self.step_until(self.events, now=1008.0)
        self.assertEqual([e["tags"]["xid"] for e in self.events()], ["43"])
        release.set()
        self.step_until(lambda: not self.agent._pending, now=1008.0)
        self.assertEqual([e["tags"]["xid"] for e in self.events()], ["43", "31"])

    def test_stopping_sends_an_xid_that_still_waits(self):
        class Lookup:
            def query(self, ev, before, after, **kw):
                return None

        self.agent.lookup, (self.agent.lookup_executor, self.agent.send_executor) = Lookup(), self.threads
        self.cfg.xid.merge_window_seconds = 60
        now = time.time()
        self.kmsg_xid(now=now)  # in its merge window
        self.kmsg_xid(now=now - 5, pid=4243, xid=43)  # waiting for the API
        self.agent.step()
        self.agent.stop()
        self.agent.run_forever()
        self.assertEqual(sorted(e["tags"]["xid"] for e in self.events()), ["31", "43"])

    def test_bad_sidecars_do_not_stop_xids(self):
        for name, data in BAD_SIDECARS.items():
            self.put(f"{name}.4242.nvcudmp.json", data, age=3600)
        self.put("odd.4242.nvcudmp.json", ODD_VALUES, age=3600)
        self.put("good.4242.nvcudmp.json", {"pid": 4242, "gpu_uuid": "GPU-aaaa", "armed_at": 900.0, "user": {"id": "jing"}})
        self.kmsg_xid()
        self.assertEqual(self.one_event()["user"], {"username": "jing"})

    def test_a_failing_join_sends_the_xid_plain(self):
        with mock.patch.object(self.agent.sidecars, "find_for_xid", side_effect=RuntimeError("boom")), \
                self.assertLogs("sentry_gpu_agent.agent", "ERROR"):
            self.kmsg_xid()
            self.agent.step(now=1005.0)
            self.one_event()

    def test_a_failing_process_lookup_sends_the_xid_plain(self):
        with mock.patch("sentry_gpu_agent.procinfo.process_info", side_effect=RuntimeError("boom")), \
                self.assertLogs("sentry_gpu_agent.agent", "ERROR"):
            self.kmsg_xid()
            self.one_event()

    def test_an_xid_that_always_fails_is_dropped_alone(self):
        real = self.agent.build_event

        def build(p, join):
            if p.ev.xid == 31:
                raise RuntimeError("boom")
            return real(p, join)

        with mock.patch.object(self.agent, "build_event", build), \
                self.assertLogs("sentry_gpu_agent.agent", "ERROR"):
            self.kmsg_xid()
            self.kmsg_xid(pid=5, xid=43)
            for t in (1005.0, 1006.0):
                self.agent.step(now=t)
        self.assertEqual(([e["tags"]["xid"] for e in self.events()], self.agent._pending), (["43"], []))
