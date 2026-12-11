import http.server
import json
import os
import socketserver
import tempfile
import threading
import tracemalloc
import unittest
from unittest import mock

from sentry_gpu_agent import envelope
from sentry_gpu_agent.envelope import Attachment, Dsn, KeyRefused, SendError, Transport, build_envelope


def parse_envelope(body):
    header, rest = body.split(b"\n", 1)
    items = []
    while rest:
        item, rest = rest.split(b"\n", 1)
        item = json.loads(item)
        items.append((item, rest[: item["length"]]))
        rest = rest[item["length"] + 1:]
    return json.loads(header), items


class DsnTest(unittest.TestCase):
    def test_parse(self):
        d = Dsn.parse("http://abc@127.0.0.1:7899/3")
        self.assertEqual(d.envelope_url, "http://127.0.0.1:7899/api/3/envelope/")
        self.assertNotIn("abc", str(d))
        self.assertEqual(Dsn.parse("https://k@s.example.com/sub/path/42").envelope_url,
                         "https://s.example.com/sub/path/api/42/envelope/")
        with self.assertRaises(ValueError):
            Dsn.parse("http://127.0.0.1:7899/3")


class Handler(http.server.BaseHTTPRequestHandler):
    status = 200
    received: list = []

    def do_POST(self):
        Handler.received.append((self.path, dict(self.headers), self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(Handler.status)
        if Handler.status == 429:
            self.send_header("Retry-After", "7")
        if Handler.status == 302:
            self.send_header("Location", "/login")
        self.end_headers()
        self.wfile.write(b"{}")

    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, *a):
        pass


class GarbageHandler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.recv(65536)
        self.request.sendall(b"not http at all\r\n\r\n")


class TransportTest(unittest.TestCase):
    def setUp(self):
        Handler.received, Handler.status = [], 200
        self.file = tempfile.TemporaryFile()
        self.addCleanup(self.file.close)

    def transport_call(self, call, handler=Handler):
        with socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler) as srv:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                return call(Transport(f"http://pubkey@127.0.0.1:{srv.server_address[1]}/3", timeout=5))
            finally:
                srv.shutdown()

    def send(self, *attachments, handler=Handler):
        return self.transport_call(lambda t: t.send({"message": "hi"}, attachments), handler)

    def test_post(self):
        data = os.urandom(12 * 1024 * 1024)  # http.client alone would need a temp file for this
        self.file.write(data)
        self.file.flush()
        eid = self.send(Attachment("d.nvcudmp", "event.nv_cudadump", "application/octet-stream", file=self.file),
                        Attachment("s.json", data=b"\x1f\n{}\n"))
        path, headers, body = Handler.received[0]
        self.assertEqual(path, "/api/3/envelope/")
        self.assertIn("sentry_key=pubkey", headers["X-Sentry-Auth"])
        header, items = parse_envelope(body)
        self.assertEqual((header["event_id"], json.loads(items[0][1])["event_id"]), (eid, eid))
        self.assertEqual((items[1][0]["attachment_type"], items[1][1]), ("event.nv_cudadump", data))
        self.assertEqual(items[2][1], b"\x1f\n{}\n")

    def test_errors(self):
        for status, retryable, retry_after in ((429, True, 7.0), (503, True, None), (400, False, None),
                                               (302, False, None)):
            Handler.status = status
            with self.assertRaises(SendError) as cm:
                self.send()
            self.assertEqual((cm.exception.retryable, cm.exception.retry_after), (retryable, retry_after))

    def test_check_key(self):
        Handler.status = 201
        self.transport_call(Transport.check_key)
        path, headers, body = Handler.received[0]
        self.assertEqual((path, headers["Upload-Defer-Length"], body), ("/api/3/upload/", "1", b""))
        self.assertNotIn("Content-Type", headers)  # Relay refuses it
        for status in (401, 403):
            Handler.status = status
            with self.assertRaises(KeyRefused):
                self.transport_call(Transport.check_key)

    def test_check_key_cannot_tell(self):
        for status in (200, 404, 405, 503):  # 503: turned off, or proxy mode
            Handler.status = status
            with self.assertLogs("sentry_gpu_agent.envelope", "WARNING") as logs:
                self.assertEqual(self.transport_call(lambda t: (t.check_key(), t.check_key())), (False, False))
            self.assertEqual(len(logs.output), 1)

    def test_check_key_not_yet(self):
        class LookingUp(Handler):
            def do_POST(self):
                self.send_response(503 if "Tus-Resumable" in self.headers else 412)
                self.end_headers()

        with self.assertRaises(SendError) as cm:
            self.transport_call(Transport.check_key, LookingUp)
        self.assertTrue(cm.exception.retryable)

    def test_broken_reply_is_retryable(self):
        with self.assertRaises(SendError) as cm:
            self.send(handler=GarbageHandler)
        self.assertTrue(cm.exception.retryable)

    def test_unreachable_is_retryable(self):
        with self.assertRaises(SendError) as cm:
            Transport("http://k@127.0.0.1:1/3", timeout=2).send({})
        self.assertTrue(cm.exception.retryable)

    def test_a_file_that_shrinks_is_retryable(self):
        self.file.write(b"x" * 5000)
        self.file.flush()
        real = build_envelope

        def shrink(*a):
            env = real(*a)
            self.file.truncate(10)
            return env

        with mock.patch.object(envelope, "build_envelope", shrink), self.assertRaises(SendError) as cm:
            self.send(Attachment("d", file=self.file))
        self.assertTrue(cm.exception.retryable)

    def test_files_are_not_held_in_memory(self):
        self.file.truncate(64 * 1024 * 1024)
        tracemalloc.start()
        self.addCleanup(tracemalloc.stop)
        env = build_envelope(Dsn.parse("http://k@h/1"), {}, (Attachment("d", file=self.file),))
        self.assertEqual(sum(len(c) for c in env), env.length)
        self.assertLess(tracemalloc.get_traced_memory()[1], 8 * 1024 * 1024)
