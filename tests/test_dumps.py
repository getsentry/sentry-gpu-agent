import errno
import gzip
import json
import os
import time
from unittest import mock

from helpers import BAD_SIDECARS, ODD_VALUES, CapturingTransport, TempDirTest, cuda_dump, make_proc
from sentry_gpu_agent.config import DumpsConfig
from sentry_gpu_agent.dumpdir import sidecar_path_for
from sentry_gpu_agent.dumps import DumpWatcher
from sentry_gpu_agent.envelope import SendError
from sentry_gpu_agent.join import RecentXids
from sentry_gpu_agent.xid import XidEvent

DUMP = cuda_dump(0, 30)  # a Warp MMU fault
# As sentry-python writes it.
SIDECAR = {"pid": 812, "reason": "on_repeat", "armed_at": 1.0, "previous_error_code": 700,
           "options": {"dsn": "http://appkey@relay:3000/9", "release": "trainer@3", "environment": "staging",
                       "server_name": "pod-a", "dist": None, "https_proxy": "http://user:secret@proxy:3128"},
           "user": {"username": "jing"}, "trace_id": "a" * 32,
           "tags": {"process.pid": "812", "gpu.uuid": "GPU-c", "node": "pod-a"},
           "contexts": {"gpu": {"uuid": "GPU-c", "name": "H100"}, "job": {"id": "991", "rank": 2, "local_rank": 0}}}


class DumpsTestBase(TempDirTest):
    def setUp(self):
        super().setUp()
        self.cfg = DumpsConfig(directory=self.dir, state_file=os.path.join(self.root, "state.json"))
        self.tr = CapturingTransport()
        self.recent = RecentXids()
        self.w = self.watcher()

    def watcher(self):
        return DumpWatcher(self.cfg, "gpu-node-7", "prod", self.tr.send, self.recent, 30.0, None, self.proc)

    def dump(self, name, data=DUMP, sidecar=None):
        if sidecar is not None:
            self.put(name + ".json", sidecar)
        return self.put(name, data)

    def ticks(self, *times):
        for t in times or (0, 5):
            self.w.tick(now=t)

    def upload(self, name, data=DUMP, sidecar=None):
        self.dump(name, data, sidecar)
        self.ticks()
        [(event, attachments)] = self.tr.sent
        return event, attachments

    def files(self):
        return sorted(os.listdir(self.dir))


class UploadTest(DumpsTestBase):
    def test_event_and_attachments(self):
        name = "pod-a.812.1764633600-a1b2c3.nvcudmp"
        event, atts = self.upload(name, sidecar=SIDECAR)
        self.assertEqual(event["event_id"], "a7d32708732c5417a5dd4c8aa5954cf8")  # sentry-python's test has the same one
        self.assertEqual((event["release"], event["environment"], event["server_name"], event["user"]),
                         ("trainer@3", "staging", "pod-a", {"username": "jing"}))
        # The same as sentry-python's own dump events, so that they group together.
        self.assertEqual(event["exception"]["values"][0]["type"], "CUDACoredump")
        self.assertEqual(event["fingerprint"], ["cuda", "coredump"])
        self.assertEqual(event["tags"], {
            "cuda.coredump": "uploaded", "cuda.coredump.armed": "on_repeat", "cuda.previous_error_code": "700",
            "job.id": "991", "rank": "2", "local_rank": "0", "process.pid": "812", "gpu.uuid": "GPU-c",
            "node": "gpu-node-7", "cuda.xid": "31", "cuda.xid_source": "inferred"})
        ctx = event["contexts"]["cuda_coredump"]
        self.assertEqual((ctx["file"], ctx["size"], ctx["upload_size"], ctx["gzip"]), (name, len(DUMP), len(DUMP), False))
        self.assertEqual(event["contexts"]["trace"]["trace_id"], "a" * 32)
        dump, side = atts
        self.assertEqual((dump["filename"], dump["attachment_type"], dump["content_type"], dump["data"]),
                         (name, "event.nv_cudadump", "application/octet-stream", DUMP))
        self.assertEqual(json.loads(side["data"])["options"]["release"], "trainer@3")
        self.assertNotIn(b"appkey", side["data"])
        self.assertNotIn(b"secret", side["data"])
        self.assertEqual(self.files(), [])

    def test_without_a_sidecar(self):
        event, _ = self.upload("host.4242.1764633600-a1b2c3.nvcudmp", cuda_dump(12))
        self.assertEqual(event["tags"], {"cuda.coredump": "uploaded", "process.pid": "4242", "node": "gpu-node-7",
                                         "cuda.xid": "43", "cuda.xid_source": "inferred"})

    def test_no_xid_is_guessed_from_other_exceptions(self):
        event, _ = self.upload("a.1.nvcudmp", cuda_dump(26))
        self.assertNotIn("cuda.xid", event["tags"])
        self.assertEqual(event["tags"]["node"], "gpu-node-7")

    def test_a_dump_the_driver_gzipped(self):
        gz = gzip.compress(DUMP)
        self.put("h.7.nvcudmp.json", SIDECAR)  # named without .gz
        event, atts = self.upload("h.7.nvcudmp.gz", gz)
        self.assertEqual((atts[0]["filename"], atts[0]["data"], atts[0]["content_type"]),
                         ("h.7.nvcudmp.gz", gz, "application/gzip"))
        self.assertEqual((event["release"], event["tags"]["cuda.xid"]), ("trainer@3", "31"))
        self.assertEqual(self.files(), [])

    def test_waits_until_the_dump_is_stable(self):
        path = self.dump("a.1.nvcudmp")
        self.ticks(100.0)
        with open(path, "ab") as f:
            f.write(b"more")
        self.ticks(101.0, 102.5)
        self.assertEqual(self.tr.sent, [])
        self.ticks(103.5)
        self.assertEqual(self.tr.sent[0][1][0]["data"], DUMP + b"more")

    def test_waits_for_the_process_to_exit(self):
        make_proc(self.proc, 55)
        make_proc(self.proc, 4242)
        self.dump("trainer-0.nvcudmp", sidecar={"pid": 55})
        self.dump("trainer-0.4242.1764633600-a1b2c3.nvcudmp")
        self.ticks(0, 10)
        self.assertEqual(self.tr.sent, [])
        for pid in (55, 4242):
            make_proc(self.proc, pid, state="Z")
        self.ticks(11)
        self.assertEqual(len(self.tr.sent), 2)

    def test_one_subdirectory_per_pod(self):
        for pod in ("trainer-0", "trainer-1"):
            self.dump(f"{pod}/7.nvcudmp", sidecar={"pid": 7, "options": {"release": pod}})
        self.put("markers/job.rank0.json", b"{}")
        self.ticks()
        self.assertEqual([e["release"] for e, _ in self.tr.sent], ["trainer-0", "trainer-1"])

    def test_bad_sidecars_do_not_stop_dumps(self):
        for name, data in (BAD_SIDECARS | {"odd": json.dumps(ODD_VALUES).encode()}).items():
            self.dump(f"{name}.4242.nvcudmp")
            self.put(f"{name}.4242.nvcudmp.json", data, age=3600)
        self.ticks()
        self.assertEqual(len(self.tr.sent), len(BAD_SIDECARS) + 1)
        self.assertEqual({e["tags"]["process.pid"] for e, _ in self.tr.sent}, {"4242"})

    def test_a_sidecar_never_costs_us_the_dump(self):
        with mock.patch("sentry_gpu_agent.events.sidecar_gpu_uuid", side_effect=[RuntimeError("boom"), None]), \
                self.assertLogs("sentry_gpu_agent.dumps", "ERROR"):
            event, atts = self.upload("a.1.nvcudmp", sidecar=SIDECAR)
        self.assertNotIn("user", event)
        self.assertEqual([a["attachment_type"] for a in atts], ["event.nv_cudadump"])


class XidJoinTest(DumpsTestBase):
    def xid(self, eid, pid=None, xid=31, ago=1.0):
        self.recent.add(XidEvent(xid=xid, source="kmsg", pid=pid, gpu_uuid="GPU-c", timestamp=time.time() - ago,
                                 fault_address="0x7f1234560000"), eid)

    def tags_and_contexts(self):
        now = time.time()
        self.dump("a.812.nvcudmp", sidecar=SIDECAR)
        self.ticks(now, now + 5)
        event = self.tr.sent[0][0]
        return event["tags"], event["contexts"]

    def test_the_driver_s_xid_wins_over_an_inferred_one(self):
        self.xid("f" * 32, pid=812)
        tags, contexts = self.tags_and_contexts()
        self.assertEqual((tags["xid"], tags["cuda.join"]), ("31", "pid"))
        self.assertNotIn("cuda.xid", tags)
        self.assertEqual((contexts["xid"]["event_id"], contexts["xid"]["fault_address"]), ("f" * 32, "0x7f1234560000"))

    def test_several_possible_xids_are_listed_not_joined(self):
        self.xid("e" * 32, ago=4)
        self.xid("f" * 32, xid=43)
        tags, contexts = self.tags_and_contexts()
        self.assertEqual((tags["cuda.join"], tags["cuda.xid"]), ("ambiguous", "31"))
        self.assertNotIn("xid", tags)
        self.assertEqual([c["event_id"] for c in contexts["cuda_join"]["candidates"]], ["e" * 32, "f" * 32])


class ClaimTest(DumpsTestBase):
    """Shared with the SDK's watcher: .uploading claims a dump, .sent marks one that is done and kept."""

    def test_skips_claimed_and_sent_dumps(self):
        self.dump("a.1.nvcudmp")
        self.put("a.1.nvcudmp.uploading", b"")
        self.dump("b.2.nvcudmp")
        self.put("b.2.nvcudmp.sent", {"sent_at": time.time()})
        self.ticks()
        self.assertEqual(self.tr.sent, [])

    def test_sent_by_the_sdk_just_before_the_claim(self):
        path = self.dump("a.1.nvcudmp")
        self.ticks(0)
        [ready] = self.w.ready(5)
        self.put("a.1.nvcudmp.sent", {"sent_at": time.time()})  # the SDK claimed, sent and released it in between
        self.assertIsNone(self.w.process(ready, 5))
        self.assertEqual((self.tr.sent, os.path.exists(path)), ([], True))

    def test_claimed_by_the_sdk_just_before_the_claim(self):
        path = self.dump("a.1.nvcudmp")
        self.ticks(0)
        [ready] = self.w.ready(5)
        os.rename(path, path + ".uploading")
        self.assertIsNone(self.w.process(ready, 5))
        self.assertEqual(self.tr.sent, [])

    def test_claimed_and_released_by_the_sdk_settles_again(self):
        path = self.dump("a.1.nvcudmp")
        self.ticks(0)
        os.rename(path, path + ".uploading")  # between two polls
        time.sleep(0.02)  # for ctime
        os.rename(path + ".uploading", path)
        self.ticks(5)
        self.assertEqual(self.tr.sent, [])  # its .sent may be about to appear
        self.ticks(8)
        self.assertEqual(len(self.tr.sent), 1)

    def test_claimed_while_uploading_and_marked_before_release(self):
        self.cfg.after_upload = "keep"
        seen = []
        real = self.tr.send

        def send(*a):
            seen.extend(self.files())
            return real(*a)

        self.w.send = send
        renames = []
        real_rename = os.rename

        def rename(src, dst):
            renames.append(self.files())
            real_rename(src, dst)

        self.dump("a.1.nvcudmp")
        with mock.patch("sentry_gpu_agent.dumps.rename", rename):
            self.ticks()
        self.assertEqual(seen, ["a.1.nvcudmp.uploading"])
        self.assertEqual(renames[-1], ["a.1.nvcudmp.sent", "a.1.nvcudmp.uploading"])
        self.assertEqual(self.files(), ["a.1.nvcudmp", "a.1.nvcudmp.sent"])
        self.ticks(10, 20)
        self.assertEqual(len(self.tr.sent), 1)

    def test_stale_claim_is_released(self):
        path = self.dump("a.1.nvcudmp")
        os.rename(path, path + ".uploading")
        claimed = os.stat(path + ".uploading").st_ctime
        self.assertEqual(self.cfg.claim_timeout_seconds, 3600.0)  # sentry-python's value too
        self.ticks(claimed + 3599)
        self.assertFalse(os.path.exists(path))
        self.ticks(claimed + 3601, claimed + 3610)
        self.assertEqual(len(self.tr.sent), 1)

    def test_planted_marker_and_claim_do_not_stop_a_dump(self):
        with mock.patch("sentry_gpu_agent.dumps.DumpWatcher._sent_at", return_value=None):  # another user's
            self.put("a.1.nvcudmp.sent", {"sent_at": time.time()})
            self.upload("a.1.nvcudmp")
        self.dump("b.2.nvcudmp")
        claimed = os.stat(self.put("b.2.nvcudmp.uploading", b"fake")).st_ctime
        self.ticks(claimed + 3601, claimed + 3602, claimed + 3610)
        self.assertIn(DUMP, [atts[0]["data"] for _, atts in self.tr.sent[1:]])

    def test_failed_upload_does_not_overwrite_a_newer_dump(self):
        def send(*a):
            self.dump("dump_1.nvcudmp", DUMP + b"newer")
            raise SendError("HTTP 503", True)

        self.dump("dump_1.nvcudmp")
        self.w.send = send
        self.ticks(0, 5)
        data = set()
        for name in self.files():
            with open(os.path.join(self.dir, name), "rb") as f:
                data.add(f.read())
        self.assertEqual(data, {DUMP, DUMP + b"newer"})

    def test_a_second_dump_of_the_same_name_is_sent_too(self):
        self.cfg.after_upload = "keep"
        self.upload("dump_1.nvcudmp")
        os.unlink(os.path.join(self.dir, "dump_1.nvcudmp"))
        self.dump("dump_1.nvcudmp", DUMP + b"newer")
        with self.assertLogs("sentry_gpu_agent.dumps", "ERROR"):  # the old marker stays
            self.ticks(10, 15, 20)
        self.assertEqual(len(self.tr.sent), 2)

    def test_no_duplicate_when_the_marker_cannot_be_written(self):
        self.cfg.after_upload = "keep"
        self.dump("a.1.nvcudmp")
        real = open

        def no_marker(path, *a, **kw):
            if str(path).endswith(".sent"):
                raise OSError(errno.ENOSPC, "disk full")
            return real(path, *a, **kw)

        with mock.patch("builtins.open", no_marker), self.assertLogs("sentry_gpu_agent.dumps", "ERROR"):
            self.ticks(0, 5, 10, 20, 400)
        self.w = self.watcher()  # nor after a restart
        self.ticks(500, 510)
        self.assertEqual(len(self.tr.sent), 1)


class PlantedFilesTest(DumpsTestBase):
    """Any pod can write to the dump directory, and the agent may run as root."""

    def test_links_are_never_uploaded(self):
        secret = self.put("../secret", b"root only")
        os.symlink(secret, os.path.join(self.dir, "a.1.nvcudmp"))
        os.link(secret, os.path.join(self.dir, "b.2.nvcudmp"))
        os.mkfifo(os.path.join(self.dir, "c.3.nvcudmp"))
        with self.assertLogs("sentry_gpu_agent.dumps", "WARNING") as logs:
            self.ticks(0, 5, 10)
        self.assertEqual((self.tr.sent, len(logs.output)), ([], 3))

    def test_a_dump_swapped_for_a_link_after_the_claim(self):
        secret = self.put("../secret", b"root only")
        path = self.dump("a.1.nvcudmp")
        real = os.rename

        def swap(src, dst):
            real(src, dst)
            if dst.endswith(".uploading"):
                os.unlink(dst)
                os.symlink(secret, dst)

        with mock.patch("sentry_gpu_agent.dumps.rename", swap), self.assertLogs("sentry_gpu_agent.dumps", "ERROR"):
            self.ticks()
        self.assertEqual((self.tr.sent, os.path.lexists(path)), ([], True))

    def test_a_folder_swapped_for_a_link(self):
        self.dump("me/config.1.nvcudmp")
        secret = self.put("../victim/config.1.json", {"tags": {"secret": "x"}})
        mine = os.path.join(self.dir, "me")

        def swap(*a):
            os.rename(mine, mine + ".old")
            os.symlink(os.path.dirname(secret), mine)
            return sidecar_path_for(*a)

        with mock.patch("sentry_gpu_agent.dumps.sidecar_path_for", swap), self.assertLogs(level="ERROR"):
            self.ticks()
        self.assertNotIn("secret", str(self.tr.sent))
        self.assertTrue(os.path.exists(secret))

    def test_only_the_dump_s_owner_can_give_it_a_sidecar(self):
        path = self.dump("a.1.nvcudmp", sidecar=SIDECAR)
        self.assertEqual(sidecar_path_for(path, os.getuid()), path + ".json")
        self.assertIsNone(sidecar_path_for(path, os.getuid() + 1))

    def test_the_sent_marker_is_not_written_through_a_link(self):
        self.cfg.after_upload = "keep"
        target = os.path.join(self.root, "target")
        self.dump("a.1.nvcudmp")
        self.ticks(0)
        [ready] = self.w.ready(5)
        real = self.tr.send

        def send(*a):
            os.symlink(target, os.path.join(self.dir, "a.1.nvcudmp.sent"))
            return real(*a)

        self.w.send = send
        with self.assertLogs("sentry_gpu_agent.dumps", "ERROR"):
            self.w.process(ready, 5)
        self.assertFalse(os.path.exists(target))

    def test_sidecar_dsn(self):
        self.assertFalse(self.cfg.use_sidecar_dsn)
        allowed = self.w.allowed_sidecar_dsn
        dsn = SIDECAR["options"]["dsn"]
        self.assertIsNone(allowed(SIDECAR, "p"))  # off by default
        self.cfg.use_sidecar_dsn = True
        with self.assertLogs("sentry_gpu_agent.dumps", "WARNING") as logs:
            self.assertIsNone(allowed(SIDECAR, "p"))  # on, but no host is allowed
            self.cfg.dsn_allowlist = ["RELAY"]
            self.assertIsNone(allowed({"options": {"dsn": "relay:3000/9"}}, "p"))
        self.assertNotIn("appkey", "".join(logs.output))
        self.assertEqual(allowed(SIDECAR, "p"), dsn)
        self.upload("a.812.nvcudmp", sidecar=SIDECAR)
        self.assertEqual(self.tr.dsns, [dsn])


class FailureTest(DumpsTestBase):
    def test_retry_keeps_the_event_id(self):
        ids = []
        real = self.tr.send

        def send(event, *a):
            ids.append(event["event_id"])
            return real(event, *a)

        self.w.send, self.tr.fail = send, [SendError("HTTP 503", True)]
        self.dump("a.1.nvcudmp")
        self.ticks(0, 5)
        self.assertEqual(self.files(), ["a.1.nvcudmp"])  # the claim is released
        self.w = self.watcher()
        self.w.send = send
        self.ticks(6, 9, 20)
        self.assertEqual((len(self.tr.sent), ids), (1, [ids[0]] * 2))

    def test_a_refused_dump_is_tried_once_per_start(self):
        tries = []

        def refuse(event, *a):
            tries.append(event["event_id"])
            raise SendError("HTTP 401", False)

        self.dump("a.1.nvcudmp")
        for start in (0, 200, 400):
            self.w = self.watcher()
            self.w.send = refuse
            self.ticks(start, start + 5, start + 100, start + 110)
        self.assertEqual(tries, tries[:1] * 3)
        self.w = self.watcher()  # the key is fixed
        self.ticks(600, 605)
        self.assertEqual((len(self.tr.sent), self.files()), (1, []))

    def test_retry_refused_off(self):
        self.cfg.retry_refused = False
        self.tr.fail = [SendError("HTTP 401", False)]
        self.dump("a.1.nvcudmp")
        self.ticks(0, 5, 100, 110)
        self.w = self.watcher()
        self.ticks(200, 210)
        self.assertEqual((self.tr.sent, self.files()), ([], ["a.1.nvcudmp"]))

    def test_a_file_error_delays_only_that_dump(self):
        self.dump("a.1.nvcudmp", b"first")
        self.dump("b.2.nvcudmp", b"second")
        real = os.rename
        broken = [1]

        def rename(src, dst):
            if broken and os.path.basename(src) == "a.1.nvcudmp":
                raise PermissionError(errno.EACCES, "denied")
            real(src, dst)

        with mock.patch("sentry_gpu_agent.dumps.rename", rename), self.assertLogs("sentry_gpu_agent.dumps", "ERROR") as logs:
            self.ticks(0)
            for seen in self.w._seen.values():
                seen.attempts = 2000  # days of failures
            self.ticks(5, 6)  # at 6 it backs off
            broken.clear()
            self.ticks(5000)
        self.assertEqual(len(logs.output), 1)
        self.assertEqual([a[0]["data"] for _, a in self.tr.sent], [b"second", b"first"])


class CleanupTest(DumpsTestBase):
    DAY = 86400

    def setUp(self):
        super().setUp()
        self.now = time.time()

    def refuse(self, name="a.1.nvcudmp", sidecar=SIDECAR):
        self.tr.fail = [SendError("HTTP 401", False)]
        path = self.dump(name, sidecar=sidecar)
        self.ticks(self.now, self.now + 5)
        return path

    def keep(self, name="a.1.nvcudmp", sidecar=SIDECAR):
        self.cfg.after_upload = "keep"
        path = self.dump(name, sidecar=sidecar)
        self.ticks(self.now, self.now + 5)
        return path

    def after(self, days):
        self.ticks(self.now + days * self.DAY)
        return self.files()

    def test_kept_too_big_and_failed_dumps(self):
        self.refuse("a.1.nvcudmp")
        self.keep("b.2.nvcudmp")
        self.cfg.max_upload_bytes = 10
        self.dump("c.3.nvcudmp", sidecar=SIDECAR)
        self.ticks(self.now + 10, self.now + 20)
        before = self.files()
        self.assertEqual(len(before), 8)
        self.put("notes.txt", b"x")
        self.assertEqual(self.after(6.9), sorted([*before, "notes.txt"]))
        with self.assertLogs("sentry_gpu_agent.dumps", "INFO") as logs:
            self.assertEqual(self.after(7.1), ["notes.txt"])
        self.assertEqual(len([m for m in logs.output if "deleted" in m]), 6)

    def test_zero_turns_it_off(self):
        self.cfg.delete_after_days = 0
        self.keep()
        self.assertEqual(len(self.after(1000)), 3)

    def test_dumps_still_to_be_sent_or_being_uploaded(self):
        self.tr.fail = [SendError("HTTP 503", True)]
        self.dump("a.1.nvcudmp")
        self.ticks(self.now, self.now + 5)
        self.keep("b.2.nvcudmp", sidecar=None)
        os.rename(os.path.join(self.dir, "b.2.nvcudmp"), os.path.join(self.dir, "b.2.nvcudmp.uploading"))
        self.keep("c.3.nvcudmp", sidecar=None)
        self.put("c.3.nvcudmp.uploading", DUMP)  # another dump of that name
        self.w.ready = lambda now: []
        before = self.files()
        self.assertEqual(self.after(30), before)

    def test_markers_this_agent_did_not_write_for_this_dump(self):
        moved = self.keep("a.1.nvcudmp", sidecar=None) + ".sent"
        with open(moved, "rb") as f:
            marker = f.read()
        self.put("b.2.nvcudmp", DUMP)
        self.put("b.2.nvcudmp.sent", marker)  # of another dump
        self.put("c.3.nvcudmp", DUMP)
        self.put("c.3.nvcudmp.sent", {"sent_at": time.time() - 60})  # the SDK's, of an earlier dump
        self.put("d.4.nvcudmp", DUMP)
        os.symlink(moved, os.path.join(self.dir, "d.4.nvcudmp.sent"))
        self.put("e.5.nvcudmp", DUMP)
        self.put("e.5.nvcudmp.sent", b"[" * 5000)
        self.put("f.6.nvcudmp", DUMP)
        self.put("f.6.nvcudmp.sent", b"[]")
        before = self.files()
        with self.assertNoLogs("sentry_gpu_agent.dumps", "WARNING"):
            self.assertEqual(self.after(30), [f for f in before if not f.startswith("a.1")])

    def test_another_users_marker(self):
        path = os.path.realpath(self.keep(sidecar=None))
        st = os.lstat(path)
        self.assertIsNotNone(self.w._sent_at(path, st))
        other = os.stat_result((*st[:4], st.st_uid + 1, *st[5:]), {"st_mtime_ns": st.st_mtime_ns})
        with mock.patch("os.geteuid", return_value=st.st_uid + 2):
            self.assertIsNone(self.w._sent_at(path, other))
        self.put("a.1.nvcudmp.sent", {"sent_at": time.time()})
        self.assertIsNotNone(self.w._sent_at(path, st))
        self.assertIsNone(self.w._sent_at(path, other))  # also when the agent runs as the marker's owner

    def sent_by_the_sdk(self, name):
        self.put(name + ".json", SIDECAR, age=90)
        self.put(name, DUMP, age=60)
        return self.put(name + ".sent", {"sent_at": self.now - 30})

    def test_dumps_the_sdk_sent(self):
        self.sent_by_the_sdk("a.1.nvcudmp")
        self.put("b.2.nvcudmp", DUMP, age=60)
        os.link(self.sent_by_the_sdk("c.3.nvcudmp"), os.path.join(self.root, "copy"))
        self.sent_by_the_sdk("d.4.nvcudmp")
        os.rename(os.path.join(self.dir, "d.4.nvcudmp"), os.path.join(self.dir, "d.4.nvcudmp.uploading"))
        self.w.ready = lambda now: []
        before = self.files()
        self.assertEqual(self.after(6.9), before)
        self.assertEqual(self.after(7.1), [f for f in before if not f.startswith("a.1")])

    def test_never_through_a_link(self):
        path = os.path.realpath(self.refuse("me/a.1.nvcudmp"))
        mine = os.path.dirname(path)
        elsewhere = os.path.join(self.root, "elsewhere")
        os.rename(mine, elsewhere)
        os.symlink(elsewhere, mine)
        self.after(30)
        self.assertEqual(sorted(os.listdir(elsewhere)), ["a.1.nvcudmp", "a.1.nvcudmp.json"])
        with self.assertRaises(OSError):  # swapped after the listing
            self.w._delete_if_old(path, self.now + 30 * self.DAY)
        self.assertEqual(sorted(os.listdir(elsewhere)), ["a.1.nvcudmp", "a.1.nvcudmp.json"])

    def test_a_hard_link_to_an_old_dump(self):
        path = self.refuse(sidecar=None)
        os.link(path, os.path.join(self.root, "copy"))
        self.assertEqual(self.after(30), ["a.1.nvcudmp"])

    def test_a_folder_swapped_for_a_link_after_the_claim(self):
        path = self.refuse("me/a.1.nvcudmp")
        mine = os.path.dirname(path)
        victim = self.put("../victim/a.1.nvcudmp.uploading", DUMP)
        real = self.w._sidecar_to_delete

        def swap(*a):
            os.rename(mine, mine + ".old")
            os.symlink(os.path.dirname(victim), mine)
            return real(*a)

        with mock.patch.object(self.w, "_sidecar_to_delete", swap), \
                self.assertLogs("sentry_gpu_agent.dumps", "WARNING"):
            self.after(30)
        self.assertEqual(os.listdir(os.path.dirname(victim)), ["a.1.nvcudmp.uploading"])

    def test_a_dump_replaced_after_the_check(self):
        path = self.keep(sidecar=None)
        real = os.rename

        def swap(src, dst):
            if dst.endswith(".uploading"):
                self.put("a.1.nvcudmp", DUMP + b"new", age=-9)
            real(src, dst)

        before = self.files()
        with mock.patch("sentry_gpu_agent.dumps.rename", swap):
            self.assertEqual(self.after(30), before)
        with open(path, "rb") as f:
            self.assertEqual(f.read(), DUMP + b"new")

    def test_a_sidecar_that_another_dump_needs(self):
        self.refuse("a.1.nvcudmp")
        self.refuse("b.2.nvcudmp")
        self.put("a.1.nvcudmp.gz", gzip.compress(DUMP))
        self.put("b.2.nvcudmp.json", SIDECAR, age=-100)  # a later process with the same name
        self.w.ready = lambda now: []
        self.assertEqual(self.after(8), ["a.1.nvcudmp.gz", "a.1.nvcudmp.json", "b.2.nvcudmp.json"])

    def test_an_old_refused_dump_is_retried_before_it_is_deleted(self):
        path = self.refuse()
        start = self.now + 8 * self.DAY
        self.w = self.watcher()
        self.tr.fail = [SendError("HTTP 503", True)]
        self.w.delete_old(start)
        self.ticks(start, start + 5, start + 4000, start + 4005)
        self.assertEqual(self.tr.dsns, [None] * 3)  # refused, 503, sent
        self.assertEqual((len(self.tr.sent), os.path.lexists(path)), (1, False))

    def test_the_age_does_not_restart(self):
        path = self.refuse()
        for day in (3, 6):
            self.w = self.watcher()
            self.tr.fail = [SendError("HTTP 401", False)]
            with mock.patch("sentry_gpu_agent.dumps.time.time", return_value=self.now + day * self.DAY):
                self.ticks(self.now + day * self.DAY, self.now + day * self.DAY + 5)
            self.assertEqual(self.tr.fail, [])  # it was tried
        self.assertTrue(os.path.lexists(path))
        self.assertEqual(self.after(7.1), [])

    def test_an_old_dump_refused_again_is_deleted(self):
        self.refuse()
        start = self.now + 8 * self.DAY
        self.w = self.watcher()
        self.tr.fail = [SendError("HTTP 401", False)]
        self.ticks(start, start + 5)
        self.assertEqual((self.tr.fail, len(self.files())), ([], 2))
        self.ticks(start + 3700)
        self.assertEqual((self.tr.sent, self.files()), ([], []))


class CompressionTest(DumpsTestBase):
    def setUp(self):
        super().setUp()
        self.cfg.gzip_min_bytes = 1000
        self.big = DUMP + b"\0" * 5000

    def test_big_dumps_are_gzipped_and_leave_no_temp_file(self):
        self.assertEqual(DumpsConfig().gzip_min_bytes, 16 * 1024 * 1024)
        event, [att] = self.upload("a.1.nvcudmp", self.big)
        self.assertEqual((att["filename"], att["content_type"]), ("a.1.nvcudmp.gz", "application/gzip"))
        self.assertEqual(gzip.decompress(att["data"]), self.big)
        ctx = event["contexts"]["cuda_coredump"]
        self.assertEqual((ctx["gzip"], ctx["size"], ctx["upload_size"]), (True, len(self.big), len(att["data"])))
        self.assertEqual((event["tags"]["cuda.xid"], self.files()), ("31", []))

    def test_compress_none(self):
        self.cfg.compress = "none"
        with mock.patch("sentry_gpu_agent.dumps.TEAPOT_RAW_LIMIT", 100), \
                self.assertLogs("sentry_gpu_agent.dumps", "WARNING") as logs:
            _, [att] = self.upload("a.1.nvcudmp", self.big)
        self.assertEqual(att["data"], self.big)
        self.assertIn("Teapot refuses raw dumps", logs.output[0])

    def test_unwritable_temp_dir_sends_the_dump_raw(self):
        self.cfg.temp_dir = "/nonexistent"
        with self.assertLogs("sentry_gpu_agent.dumps", "WARNING"):
            _, [att] = self.upload("a.1.nvcudmp", self.big)
        self.assertEqual(att["data"], self.big)

    def test_too_big_to_send_raw_waits_for_temp_space(self):
        self.cfg.temp_dir, self.cfg.max_upload_bytes = "/nonexistent", 2000
        self.dump("a.1.nvcudmp", self.big)
        self.dump("b.2.nvcudmp", b"small")
        self.ticks()
        self.assertEqual([a[0]["filename"] for _, a in self.tr.sent], ["b.2.nvcudmp"])
        self.cfg.temp_dir = ""
        self.ticks(20, 30)
        self.assertEqual(self.tr.sent[1][1][0]["filename"], "a.1.nvcudmp.gz")

    def test_too_large_sends_the_event_and_keeps_the_dump(self):
        self.cfg.gzip_min_bytes, self.cfg.max_upload_bytes = 0, 1024 * 1024
        event, atts = self.upload("a.1.nvcudmp", DUMP + os.urandom(5 * 1024 * 1024))
        self.assertEqual((event["tags"]["cuda.coredump"], event["tags"]["cuda.xid"], atts), ("too_large", "31", []))
        ctx = event["contexts"]["cuda_coredump"]
        self.assertTrue(ctx["upload_size_is_minimum"])
        self.assertLess(ctx["upload_size"], 3 * 1024 * 1024)  # compressing stopped at the limit
        self.assertEqual(self.files(), ["a.1.nvcudmp", "a.1.nvcudmp.sent"])
        self.ticks(10, 20)
        self.assertEqual(len(self.tr.sent), 1)
