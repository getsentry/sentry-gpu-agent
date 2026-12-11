import os
import time
from unittest import mock

from helpers import BAD_SIDECARS, ODD_VALUES, TempDirTest
from sentry_gpu_agent.dumpdir import pid_from_dump_name
from sentry_gpu_agent.sidecar import load_sidecar, redacted, sidecar_job_tags, sidecar_pid, user_name


class LoadSidecarTest(TempDirTest):
    def test_bad_files_are_logged_and_set_aside(self):
        for name, data in BAD_SIDECARS.items():
            with self.subTest(name):
                path = self.put(f"{name}.1.nvcudmp.json", data, age=3600)
                with self.assertLogs("sentry_gpu_agent.sidecar", "WARNING"):
                    self.assertIsNone(load_sidecar(path))
                self.assertFalse(os.path.exists(path))
                with open(path + ".bad", "rb") as f:
                    self.assertEqual(f.read(), data)

    def test_odd_values_are_dropped(self):
        side = load_sidecar(self.put("o.1.nvcudmp.json", ODD_VALUES | {"user": {"id": "jing"}}))
        self.assertEqual(side["user"], {"id": "jing"})
        for key in ("armed_at", "gpu_uuid", "release", "trace_id", "fingerprint"):
            self.assertNotIn(key, side)
        self.assertEqual(side["contexts"], {"process": {"pid": True}, "trace": {}})
        self.assertIsNone(sidecar_pid(side))

    def test_nan_is_not_valid_json(self):
        side = load_sidecar(self.put("n.1.nvcudmp.json", b'{"contexts": {"run": {"loss": NaN}}}'))
        self.assertEqual(side["contexts"]["run"], {"loss": None})

    def test_a_file_still_being_written_is_left_alone(self):
        path = self.put("w.1.nvcudmp.json", b'{"pid": 1')
        self.assertIsNone(load_sidecar(path))
        self.assertTrue(os.path.exists(path))

    def test_fifo_and_symlink_are_never_read(self):
        secret = self.put("../secret", b'{"user": {"id": "secret"}}')
        fifo, link = (os.path.join(self.dir, n) for n in ("f.1.nvcudmp.json", "l.2.nvcudmp.json"))
        os.mkfifo(fifo)
        os.symlink(secret, link)
        t0 = time.monotonic()
        self.assertIsNone(load_sidecar(fifo))
        self.assertIsNone(load_sidecar(link))
        self.assertLess(time.monotonic() - t0, 1.0)

    def test_the_sdk_s_marker_files_are_not_renamed(self):
        path = self.put("markers/job.rank0.json", b"[1]", age=3600)
        self.assertIsNone(load_sidecar(path))
        self.assertTrue(os.path.exists(path))

    def test_a_bad_file_that_cannot_be_set_aside_is_logged_once(self):
        path = self.put("p.1.nvcudmp.json", b"[]", age=3600)
        with mock.patch("os.rename", side_effect=PermissionError(13, "denied")):
            with self.assertLogs("sentry_gpu_agent.sidecar", "WARNING"):
                load_sidecar(path)
            with self.assertNoLogs("sentry_gpu_agent.sidecar", "WARNING"):
                load_sidecar(path)


class FieldsTest(TempDirTest):
    def test_pid(self):
        self.assertEqual(sidecar_pid({"pid": 5, "tags": {"process.pid": "6"}}), 5)
        self.assertEqual(sidecar_pid({"tags": {"process.pid": "6"}, "contexts": {"process": {"pid": 7}}}), 6)
        self.assertEqual(sidecar_pid({"contexts": {"process": {"pid": 7}, "job": {"pid": 8}}}), 7)
        self.assertIsNone(sidecar_pid({"contexts": {"job": {"pid": 8}}}))

    def test_job_tags(self):
        side = {"contexts": {"job": {"id": "991", "rank": 2, "local_rank": 0, "world_size": 8}}}
        self.assertEqual(sidecar_job_tags(side), {"job.id": "991", "rank": "2", "local_rank": "0"})
        self.assertEqual(sidecar_job_tags(side | {"tags": {"rank": "5"}})["rank"], "5")

    def test_user_name_is_picked_as_sentry_s_user_display(self):
        self.assertEqual(user_name({"id": 5, "username": "jing", "email": "j@x"}), "j@x")
        self.assertEqual(user_name({"id": 5, "username": "jing"}), "jing")
        self.assertEqual(user_name({"id": 5}), "5")
        self.assertIsNone(user_name(None))

    def test_redacted(self):
        side = {"dsn": "http://key@h/1", "options": {"dsn": "http://key@h/1", "https_proxy": "http://u:key@p",
                                                     "cert_file": "/c.pem", "key_file": "/k.pem", "release": "r"}}
        self.assertEqual(redacted(side), {"options": {"release": "r"}})

    def test_pid_from_dump_name(self):
        for name, pid in (
            ("trainer-0.4242.1764633600-a1b2c3.nvcudmp", 4242), ("/d/node.example.com.812.1764633600-0f.nvcudmp.gz", 812),
            ("gpu-node-7.4242.1733100000.nvcudmp", 4242), ("host.4242.nvcudmp", 4242), ("4242.nvcudmp", 4242),
            ("dump_4242.nvcudmp", 4242), ("4242.1733100000.nvcudmp", 4242),
            ("trainer-0.nvcudmp", None), ("gpu-node-17.nvcudmp.gz", None), ("core.nvcudmp", None),
            ("trainer-0.1733100000.nvcudmp", None), ("h.٣.nvcudmp", None), ("h." + "9" * 200 + ".nvcudmp", None),
        ):
            self.assertEqual(pid_from_dump_name(name), pid, name)
