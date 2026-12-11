"""Command line: ``run`` the daemon, ``replay`` recorded kernel-log lines, print ``facts``."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import signal
import sys
from typing import Optional

from . import __version__, kmsg
from .agent import Agent
from .config import load


def _setup_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load(args.config)
    _setup_logging(args.log_level or cfg.log_level)
    if not cfg.dsn:
        logging.error("no DSN: set dsn in the config file or SENTRY_DSN")
        return 2
    agent = Agent(cfg)

    def _stop(signum: int, _frame: object) -> None:
        logging.info("signal %d: stopping", signum)
        agent.stop()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    agent.start()
    logging.info("sentry-gpu-agent %s on node %s; Xid sources %s; sending to %s", __version__,
                 cfg.node_name, cfg.xid.sources, agent.transport.dsn if agent.transport else "-")
    agent.run_forever()
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    """Parse recorded kernel-log lines; print the events, or send them with ``--send``."""
    cfg = load(args.config)
    _setup_logging(args.log_level or cfg.log_level)
    with open(args.file, errors="replace") if args.file != "-" else sys.stdin as f:
        lines = f.readlines()
    events = kmsg.parse_lines(lines, window=cfg.xid.group_window_seconds)
    if not args.send:
        cfg.dsn = ""
    cfg.xid.sources = []  # replay is the only source
    agent = Agent(cfg, nvml="auto" if args.nvml else None)
    agent.init_nvml()
    if args.local_gpu is not None and agent.inventory and agent.inventory.gpus:
        gpu = agent.inventory.gpus[args.local_gpu]
        for ev in events:  # pretend the recorded Xids happened on this machine's GPU
            ev.pci_bus_id, ev.gpu_uuid = gpu.pci_bus_id, gpu.uuid
    for ev in events:
        if args.send:
            agent.submit(ev)
        else:
            agent._accept(ev, None)
    if args.send:
        agent.drain(deadline=cfg.join.wait_seconds + 30 if agent.lookup else 30)
        for ev, eid in agent.sent:
            print(json.dumps({"xid": ev.xid, "gpu": ev.gpu_key, "pid": ev.pid, "event_id": eid}))
        return 0 if len(agent.sent) == sum(cfg.xid.reports(ev.xid) for ev in events) else 1
    for p in agent._pending:
        if not cfg.xid.reports(p.ev.xid):
            continue
        print(json.dumps(agent.build_event(p, {}), indent=2 if args.pretty else None))
    return 0


def cmd_facts(args: argparse.Namespace) -> int:
    cfg = load(args.config)
    _setup_logging(args.log_level or cfg.log_level)
    agent = Agent(cfg)
    agent.init_nvml()
    print(json.dumps(dataclasses.asdict(agent.inventory) if agent.inventory else None, indent=2))
    return 0


def cmd_check_config(args: argparse.Namespace) -> int:
    cfg = load(args.config)
    d = dataclasses.asdict(cfg)
    for section in (d, d["dumps"]):
        if section["dsn"]:
            section["dsn"] = "<set>"
    print(json.dumps(d, indent=2))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="sentry-gpu-agent", description=__doc__)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument("-c", "--config", help="TOML config file")
        p.add_argument("--log-level", help="debug, info, warning, error")
        return p

    common(sub.add_parser("run", help="run the agent")).set_defaults(func=cmd_run)
    rp = common(sub.add_parser("replay", help="parse recorded dmesg lines (file or -)"))
    rp.add_argument("file")
    rp.add_argument("--send", action="store_true", help="send the events to the DSN")
    rp.add_argument("--no-nvml", dest="nvml", action="store_false", help="don't read the local GPUs")
    rp.add_argument("--local-gpu", type=int, metavar="INDEX",
                    help="attribute the recorded Xids to this local GPU (for end-to-end tests)")
    rp.add_argument("--pretty", action="store_true")
    rp.set_defaults(func=cmd_replay)
    common(sub.add_parser("facts", help="print the NVML GPU inventory")).set_defaults(func=cmd_facts)
    common(sub.add_parser("check-config", help="print the effective config")).set_defaults(
        func=cmd_check_config)
    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as e:
        print(f"sentry-gpu-agent: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
