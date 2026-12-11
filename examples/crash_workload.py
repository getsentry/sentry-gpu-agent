"""A GPU job that crashes on purpose, standing in for an SDK-instrumented workload.

It does what the Phase 1 integration and Phase 3 arming will do, by hand, so the agent's joins
can be tested before those exist:

- ``sentry_sdk.init`` with tags ``gpu.uuid`` and ``process.pid``, and ``user`` = the job owner;
- with ``--arm``, the CUDA coredump env vars plus a sidecar ``<dump>.json`` (pid, GPU UUID,
  trace id, release, user, job tags) written before CUDA starts.

Modes: ``oob`` (Triton store far out of bounds: CUDA error 700, Xid 31) and ``assert``
(device-side assert: error 710, Xid 43).

With ``--integration`` it uses sentry-python's own PyTorchIntegration instead (which tags
``process.pid``, ``gpu.uuid``, job and rank itself). ``--no-pid-tag`` leaves ``process.pid`` off, as
an SDK without the integration would, to show the agent's time-only join (``cuda.join: time``).

Usage: SENTRY_DSN=... python crash_workload.py oob --user alice [--arm --dump-dir DIR]
"""

import argparse
import json
import os
import socket
import time

LIGHTWEIGHT = ("skip_nonrelocated_elf_images,skip_global_memory,skip_shared_memory,"
               "skip_local_memory,skip_constbank_memory")


def gpu_uuid(index=0):
    import pynvml
    pynvml.nvmlInit()
    u = pynvml.nvmlDeviceGetUUID(pynvml.nvmlDeviceGetHandleByIndex(index))
    return u.decode() if isinstance(u, bytes) else u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["oob", "assert"])
    ap.add_argument("--user", default="alice")
    ap.add_argument("--job", default="job-1")
    ap.add_argument("--arm", action="store_true")
    ap.add_argument("--dump-dir", default="/root/sgagent/dumps")
    ap.add_argument("--integration", action="store_true", help="use sentry-python's PyTorchIntegration")
    ap.add_argument("--no-pid-tag", action="store_true", help="don't tag process.pid")
    args = ap.parse_args()

    import sentry_sdk
    integrations = []
    if args.integration:
        from sentry_sdk.integrations.pytorch import PyTorchIntegration
        integrations.append(PyTorchIntegration())
    sentry_sdk.init(dsn=os.environ["SENTRY_DSN"], release="crash-workload@0.1",
                    server_name=socket.gethostname(), default_integrations=True,
                    integrations=integrations)
    uuid = gpu_uuid()
    if not args.integration:
        sentry_sdk.set_tag("gpu.uuid", uuid)
        if not args.no_pid_tag:
            sentry_sdk.set_tag("process.pid", str(os.getpid()))
    sentry_sdk.set_tag("job.id", args.job)
    sentry_sdk.set_tag("rank", "0")
    sentry_sdk.set_user({"username": args.user})
    trace_id = sentry_sdk.get_current_scope().get_trace_context().get("trace_id")

    if args.arm:  # Phase 3 arming, before CUDA initialises
        os.makedirs(args.dump_dir, exist_ok=True)
        dump = os.path.join(args.dump_dir, f"{socket.gethostname()}.{os.getpid()}.nvcudmp")
        os.environ.update(CUDA_ENABLE_COREDUMP_ON_EXCEPTION="1", CUDA_COREDUMP_GENERATION_FLAGS=LIGHTWEIGHT,
                          CUDA_COREDUMP_FILE=dump)
        with open(dump + ".json", "w") as f:
            json.dump({"pid": os.getpid(), "gpu_uuid": uuid, "trace_id": trace_id,
                       "release": "crash-workload@0.1", "user": {"username": args.user},
                       "server_name": socket.gethostname(), "environment": "production",
                       "tags": {"gpu.uuid": uuid},  # job tags come from contexts.job, as sentry-python's
                       "contexts": {"job": {"id": args.job, "rank": 0, "local_rank": 0}},
                       "reason": "always",
                       "armed_at": time.time()}, f)

    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def bad_store(ptr, shift, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(ptr + offs + shift, offs * 2)

    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    print(f"[workload] pid={os.getpid()} gpu={uuid} mode={args.mode} armed={args.arm} "
          f"integration={args.integration} pid_tag={not args.no_pid_tag} trace={trace_id}",
          flush=True)
    try:
        if args.mode == "oob":
            x = torch.zeros(1024, dtype=torch.int32, device="cuda")
            bad_store[(4,)](x, 1 << 30, BLOCK=256)
            x.sum().item()
        else:
            t = torch.randn(10, device="cuda")
            t[torch.tensor([5, 50], device="cuda")].sum().item()
    except Exception as e:  # what the Phase 1 integration will report
        with sentry_sdk.new_scope() as scope:
            scope.set_level("fatal")
            scope.set_tag("cuda.error_code", str(getattr(e, "error_code", "")))
            scope.fingerprint = ["cuda", str(getattr(e, "error_code", type(e).__name__))]
            eid = sentry_sdk.capture_exception(e)
        sentry_sdk.flush(10)
        print(f"[workload] raised {type(e).__name__}; sent SDK event {eid}", flush=True)
        os._exit(1)
    print("[workload] no error raised", flush=True)


if __name__ == "__main__":
    main()
