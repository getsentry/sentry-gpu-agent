import contextlib
import dataclasses
import io
import json
import os
import tempfile
import unittest

from helpers import FIXTURES
from sentry_gpu_agent import cli
from sentry_gpu_agent.config import Config, load

EXAMPLE = os.path.join(os.path.dirname(__file__), "..", "config", "sentry-gpu-agent.toml")


class ConfigTest(unittest.TestCase):
    def test_example_config_is_the_defaults(self):
        cfg = load(EXAMPLE, env={"NODE_NAME": "n"})
        default = Config(node_name="n")
        self.assertEqual(dataclasses.asdict(cfg), dataclasses.asdict(default))

    def test_env_overrides(self):
        cfg = load(None, env={"SENTRY_DSN": "http://k@h/1", "NODE_NAME": "gpu-7",
                              "SENTRY_GPU_AGENT_DUMPS_DSN": "http://k2@h/2"})
        self.assertEqual((cfg.dsn, cfg.node_name, cfg.dumps_dsn), ("http://k@h/1", "gpu-7", "http://k2@h/2"))

    def test_xid_choice(self):
        with tempfile.NamedTemporaryFile("w", suffix=".toml") as f:
            f.write("[xid]\nonly = [31, 13, 79]\n[xid.levels]\n79 = 'fatal'\n")
            f.flush()
            xid = load(f.name, env={}).xid
        self.assertEqual((xid.only, xid.levels), ([31, 13, 79], {79: "fatal"}))

    def test_mistakes_are_errors(self):
        for text, error in (("[xid]\nsourcse = ['nvml']\n", "xid.sourcse"),
                            ("[xid]\nsources = ['dmesg']\n", "unknown source"),
                            ("[xid]\nonly = [31, 13]\nignore = [13]\n", "both name 13"),
                            ("[xid]\nonly = 31\n", "xid.only must be a list"),
                            ("[xid]\nonly = [31, '13']\n", "xid.only: '13'"),
                            ("[xid]\nignore = [true]\n", "xid.ignore: True"),
                            ("[dumps]\ndelete_after_days = -1\n", "dumps.delete_after_days"),
                            ("[dumps]\ndelete_after_days = nan\n", "dumps.delete_after_days"),
                            ("[dumps]\ndelete_after_days = false\n", "dumps.delete_after_days"),
                            ("[dumps]\nretry_refused = 'no'\n", "dumps.retry_refused"),
                            ("[xid.levels]\nfoo = 'error'\n", "xid.levels: 'foo'"),
                            ("[xid.levels]\n43 = 'loud'\n", "'loud' for Xid 43")):
            with tempfile.NamedTemporaryFile("w", suffix=".toml") as f:
                f.write(text)
                f.flush()
                with self.assertRaisesRegex(ValueError, error):
                    load(f.name, env={})


class ReplayCliTest(unittest.TestCase):
    def test_replay_leaves_out_filtered_xids(self):
        with tempfile.NamedTemporaryFile("w", suffix=".toml") as f:
            f.write("[xid]\nignore = [13]\n")
            f.flush()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                cli.main(["replay", os.path.join(FIXTURES, "dmesg", "xid13_then_31.log"), "--no-nvml",
                          "--log-level", "error", "-c", f.name])
        self.assertEqual([json.loads(line)["tags"]["xid"] for line in out.getvalue().splitlines()], ["31"])

    def test_replay_prints_events(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cli.main(["replay", os.path.join(FIXTURES, "dmesg", "xid13_block.log"), "--no-nvml",
                           "--log-level", "error"])
        self.assertEqual(rc, 0)
        [event] = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(event["tags"]["xid"], "13")
        self.assertEqual(event["tags"]["process.pid"], "2218")
        self.assertEqual(event["tags"]["gpu.uuid"], "GPU-f8da821f-e9aa-9436-2b31-8b78d536f308")
        self.assertEqual(len(event["contexts"]["xid"]["kernel_log"]), 7)
