import calendar
import io
import json
import unittest
import urllib.error
import urllib.parse

from sentry_gpu_agent.lookup import LookupFailed, SentryLookup
from sentry_gpu_agent.xid import XidEvent

TS = float(calendar.timegm((2026, 12, 2, 10, 0, 0)))


def row(eid, pid=None, second=1, gpu="G", server="pod-a", **kw):
    return {"id": eid, "project": "p", "tags[gpu.uuid]": gpu, "tags[process.pid]": pid, "server_name": server,
            "timestamp": f"2026-12-02T10:00:{second:02}"} | kw


class SentryLookupTest(unittest.TestCase):
    def query(self, rows, pids=(), gpu="G", **kw):
        def opener(req):
            self.request = req
            return io.BytesIO(json.dumps({"data": rows}).encode())

        ev = XidEvent(xid=31, source="nvml", gpu_uuid=gpu, timestamp=TS)
        return SentryLookup("http://s", "o", "tok", [5], opener=opener).query(ev, 30, 45, set(pids), **kw)

    def test_request(self):
        self.query([])
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.request.full_url).query)
        self.assertEqual((q["query"], q["project"], q["start"], q["end"]),
                         (['gpu.uuid:"G" !has:xid'], ["5"], ["2026-12-02T09:59:30"], ["2026-12-02T10:00:45"]))
        self.assertIn("server_name", q["field"])
        self.assertEqual(self.request.headers["Authorization"], "Bearer tok")

    def test_pid_match_wins_over_a_nearer_event(self):
        m = self.query([row("near", "999", 1), row("same", "7", 9, trace="t", **{"user.display": "jing"})], {98765, 7},
                       allow_time=False)
        self.assertEqual((m.how, m.fields["sdk_event"]["event_id"]), ("pid", "same"))
        self.assertEqual((m.fields["trace_id"], m.fields["user"]), ("t", "jing"))

    def test_another_gpu_never_matches(self):
        self.assertIsNone(self.query([row("other", "1", gpu="H"), row("unknown", "1", gpu=None)], {1}))

    def test_pods_with_the_same_pid_on_one_gpu(self):
        rows = [row("a", "1", server="pod-a"), row("b", "1", server="pod-b")]
        m = self.query(rows, {1})
        self.assertEqual((m.how, [c["server_name"] for c in m.candidates]), ("ambiguous", ["pod-a", "pod-b"]))
        m = self.query(rows, {1}, host="pod-b")
        self.assertEqual((m.how, m.fields["sdk_event"]["event_id"]), ("pid", "b"))
        # The SDK was given another server_name: the pid alone decides, as before.
        self.assertEqual(self.query(rows[:1], {1}, host="pod-z").how, "pid")
        # By time, the same pid in two pods is two processes too.
        self.assertEqual(self.query(rows).how, "ambiguous")

    def test_time_match_is_one_process_and_only_on_request(self):
        rows = [row("far", "70", 20), row("near", "70", 1)]
        self.assertIsNone(self.query(rows, allow_time=False))
        m = self.query(rows)
        self.assertEqual((m.how, m.fields["sdk_event"]["event_id"]), ("time", "near"))
        m = self.query([*rows, row("no pid", None, 5)])
        self.assertEqual((m.how, [c["event_id"] for c in m.candidates]), ("ambiguous", ["near", "no pid", "far"]))

    def test_exclusive_pids_rule_out_other_processes(self):
        self.assertIsNone(self.query([row("other", "16538")], {16570}, exclusive=True))
        self.assertEqual(self.query([row("no pid")], {16570}, exclusive=True).how, "time")
        self.assertEqual(self.query([row("maybe", "16538")], {16570}).how, "time")

    def test_unreachable_api_is_not_an_empty_answer(self):
        def opener(req):
            raise urllib.error.URLError("timed out")

        with self.assertLogs("sentry_gpu_agent.lookup", "WARNING"), self.assertRaises(LookupFailed):
            SentryLookup("http://s", "o", "t", [], opener=opener).query(
                XidEvent(xid=31, source="nvml", gpu_uuid="G", timestamp=0.0), 30, 45, set())

    def test_no_gpu_no_query(self):
        self.assertIsNone(self.query([row("x")], gpu=None))
        self.assertFalse(hasattr(self, "request"))
