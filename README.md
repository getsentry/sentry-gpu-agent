# sentry-gpu-agent

A small per-node agent that reports NVIDIA GPU failures to Sentry:

- **Xids.** It reads them from NVML Xid events (unprivileged) and/or the kernel log
  (`NVRM: Xid (PCI:…): 31, pid=…, name=…`). Each one becomes a Sentry event tagged with the node,
  GPU UUID, driver and Xid. It is grouped per node, so "one node failing for many users" is an
  ordinary issue alert.
- **CUDA coredumps.** It watches a dump directory and uploads each finished `.nvcudmp` and its
  sidecar JSON as an `event.nv_cudadump` attachment as soon as the file stops growing.
- **Joins.** Where it can, it links an Xid to the SDK's error event and to the dump of the same
  failure, by pid or by GPU UUID and time.

Status: prototype (Phase 2 of the CUDA plan). Not released; no CI yet.

## Why Python

- **NVML without cgo.** `nvidia-ml-py` is a ctypes wrapper over `libnvidia-ml.so.1`, so the same
  file runs on any driver and architecture. In Go, `go-nvml` needs cgo, which makes cross-builds
  and static binaries harder: exactly the thing a Go agent is usually chosen for.
- **Nothing else to install.** The standard library covers the envelope transport, TOML config,
  `/dev/kmsg` and directory polling. GPU nodes and the NGC images already have Python 3, so a
  prototype can be copied to a node and run.
- **Shared code with sentry-python.** The Phase 1 and 3 SDK work (the PyTorch integration, the
  dump watcher subprocess) is Python. The sidecar format and the claim protocol live in one
  language on both sides.
- **The cost:** about 25 MB of resident memory and an interpreter in the image. That's fine for a
  DaemonSet.

## How it works

```
NVML Xid events ─┐                       ┌─ /proc/<pid> (name, uid, pod, job env allowlist)
/dev/kmsg lines ─┼─ assemble ─ merge ──── join ─┼─ dump sidecars (trace id, user, job)        ─ envelope ─ Relay
(file / stdin)  ─┘  (multi-line) (2 s)          └─ Sentry API: the SDK event on the same GPU/pid
dump dir ── settle (size stable, pid gone) ── claim (rename .uploading) ── gzip ── envelope ─ Relay
```

### Xid sources

| Source | Needs | Gives |
|---|---|---|
| `nvml` | NVML only. Works in an unprivileged container . | Xid number, GPU. The pid comes from NVML's running-process list (see below). |
| `kmsg` | `/dev/kmsg` readable: `CAP_SYSLOG`, or `kernel.dmesg_restrict=0`; in a container, `privileged` | pid, process name, channel, every line of the Xid, and for Xid 31 the **fault address**, fault type, access type and MMU engine |
| `file`, `stdin` | a log file, or a pipe from `journalctl -kf` / `dmesg -w` | the same as `kmsg` |

When `nvml` and a kernel-log source are both on, the same Xid seen by both is merged into one event
(`xid.source: kmsg+nvml`). For some crashes the kernel log prints an Xid 13 with no pid next to the Xid 31
or 43 of the crash. On the same GPU and within `merge_window_seconds` its text goes into that event, unless
the filters report 13 but not the other. Any other Xid 13 is its own event.

With dumps armed, the address of an Xid 31 can be wrong (`UNRECOGNIZED_CLIENT`). It is then left out.

One Xid often logs several lines. Xid 13, for example, prints the SM warp exception, the global
exception, the ESR registers and the channel line. Lines with the same GPU and Xid number within
`group_window_seconds` fold into one event. When those lines name different pids, the pid on the
channel line wins: the summary lines carry whatever task was current (`kubelet` in a real Xid 95).

**NVML has no pid.** The agent remembers the compute processes it saw on each GPU over the last
`process_memory_seconds`. When an Xid arrives and exactly one of them is still alive, it is the
owner (`xid.pid_source: nvml_running_processes`). On the RTX 3080 test box this named the right
process in every unarmed run (seven of seven).

### The Sentry event

- **Title:** `Xid 31: GPU memory page fault on node <node>`.
- **Level:** `error` for application Xids (13, 31, 43), `fatal` for hardware Xids (48, 63, 64, 74,
  79, 94, 95…).
- **Tags:**
  - Xid: `xid`, `xid.name`, `xid.category` (`application`, `hardware`, `driver`, `follow_on` or
    `unknown`), `xid.source`;
  - node and GPU: `node`, `gpu.uuid`, `gpu.pci_bus_id`, `gpu.name`, `driver`, `gpu.mig_instance`;
  - process and job: `process.pid`, `process.name`, `job.id`, `rank`, `local_rank`, `k8s.pod_uid`;
  - from the join: `sdk.event_id`, and `cuda.join`: `pid` when the SDK event or sidecar was matched
    by pid, `time` when only by GPU and time (look twice at those).
- **Contexts:**
  - `xid`: message, every line, fault address, fault type, access type, MMU engine, channel,
    other pids;
  - `gpu`: NVML facts;
  - `process`;
  - `trace`: the SDK's trace id, when joined;
  - `sdk_event`: event id, project, title and link.
- **`user`:** the job owner, always as `username`, so that one person counts once. In order of
  preference:
  1. the sidecar's user, then the SDK event's (from the API join): the email, else the name, else
     the id, as in Sentry's `user.display`;
  2. the Linux user that owns the pid, unless it is root or has no name;
  3. `job <id>`, else `pod <uid>`: root and container uids are the same on every job.
- **Fingerprint:** `["gpu-xid", "{node}", "{xid}"]`. This is configurable; add `{gpu_uuid}` to
  split per GPU.

### Choosing which Xids to report

By default every Xid is reported. In `[xid]` (in Kubernetes, in the DaemonSet's ConfigMap):

```toml
only = [31, 13, 79]         # only 31, 13 and 79
```

```toml
ignore = [43]               # everything except 43
```

- A number in both lists, a non-number or an unknown level stops the agent at start, with a message
  that names it.
- `levels = {43 = "warning"}` gives some Xids another Sentry level.
- A filtered Xid sends no event and is logged at debug. It still joins a dump of the same failure:
  there it explains a crash and adds no noise. The dump's `contexts.xid` then has no `event_id`.
- The filter never drops a dump.

### The bad-node alert

Each issue is "Xid N on node X", so "seen by more than N users in a day" means "N job owners
failed on this node". `deploy/sentry/` has both alerts as workflow JSON, plus a script that creates
them through the workflow API (the legacy `/projects/…/rules/` endpoint is gone on current Sentry):

```sh
SENTRY_AUTH_TOKEN=… deploy/sentry/create-alert-rules.sh https://sentry.io <org> <project id> [<crash project id> ...]
```

- **Bad node:** application Xid (`xid.category:application`) and more than 3 unique users in 1 day.
- **Hardware Xid:** a new or regressed issue with `xid.category:hardware`.
- **Dashboard (`gpu-machines-dashboard.json`):** users and failures per machine, over the Xid
  project and the crash projects you name. New machines appear by themselves. It sends no alert.

Running it again makes nothing twice: what is already there is kept as it is, and printed with its id.

### CUDA coredumps

- **When a dump is finished:** its size and mtime haven't changed for `settle_seconds` and, with
  `wait_for_pid_exit`, its pid has exited. The driver calls `abort()` only after the dump is
  written. With a named-pipe gzip, the `.gz` grows until the reader exits.
- **Names and pids:** sentry-python writes `<host>.<pid>.<start>-<random>.nvcudmp` (or
  `.nvcudmp.gz`) with the sidecar `<dump>.json`. The pid comes from the sidecar's `pid`, else its
  `process.pid` tag, else `contexts.process.pid` (never `contexts.job`, which sentry-python no
  longer puts a pid in); the file name is only a fallback, and only whole dot-separated fields count: `<host>.<pid>.<start>-<random>`,
  `<host>.<pid>[.<t>]`, `<pid>`, `dump_<pid>`. Names are not assumed to be bare pids, and digits
  inside a host such as `trainer-0` are never taken for one.
- **The envelope:**
  - an event built from the sidecar: release, environment, server name, user, tags, contexts and
    the trace id. It is named as sentry-python names its own dump events, so the two uploaders'
    events look and group alike: exception `CUDACoredump`, fingerprint `["cuda", "coredump"]`, tags
    `cuda.coredump: uploaded` (or `too_large`), `cuda.coredump.armed` (the sidecar's `reason`),
    `job.id`, `rank` and `local_rank` (from the sidecar's tags or `contexts.job`), and context
    `cuda_coredump` with `file`, `size`, `upload_size` and `gzip` (plus the agent's `first_seen`,
    `finished`, `uploaded_by`);
  - the dump as `attachment_type: event.nv_cudadump`. A dump larger than `gzip_min_bytes`
    (16 MiB) is gzipped first, streaming in 1 MiB chunks to a temp file in `temp_dir` (next to the dump by default), and sent as
    `<name>.nvcudmp.gz` (`application/gzip`). Smaller dumps go raw (`application/octet-stream`), and
    a `.nvcudmp.gz` from the driver goes as it is. Teapot refuses raw dumps over 256 MiB, so with
    `compress = "none"` the agent warns about those;
  - the sidecar as a plain attachment, with the DSN, proxy and certificate settings removed.

  Relay's GPU-crash split sends it on to Teapot.
- **Where it goes:** `dumps.dsn`, else `dsn`: the agent's own configuration. The sidecar's DSN
  (`options.dsn`, which sentry-python writes) is ignored by default, because anything that can
  write to the dump directory could otherwise make the agent POST to any URL. With
  `use_sidecar_dsn = true` the dump goes to the application's project named in the sidecar, but
  only when that DSN's host is in `dumps.dsn_allowlist`. A sidecar DSN for any other host, or a
  malformed one, is logged (without its key) and ignored, and the dump goes to the agent's DSN.
- **Dumps that are too big:** over `max_upload_bytes` after compression, only the event is sent,
  tagged `cuda.coredump: too_large`, and the dump stays on disk until it is old (next point).
- **Old dumps:** a dump that stays on disk (too large, failed for good, sent with
  `after_upload = "keep"`, or sent by the SDK) is deleted with its sidecar `delete_after_days` (7) after
  that happened, and logged. `0` turns this off. Never deleted: a dump still to be sent or being
  uploaded, links, and other files. A `.sent` marker counts only if it belongs to the dump's owner (the
  agent's own also to the agent) and is not of an earlier dump. Claimed first (see below), so no upload
  can start meanwhile. The SDK's own limits (by count and size) still apply, and may delete earlier.
- **Refused dumps:** one the server refuses (such as 401 for a wrong key), or that ran out of retries, is
  not tried again until the agent restarts, then once per start (`retry_refused = false` turns this
  off). A dump that is already old gets that try before it is deleted; another refusal doesn't make it
  younger.
- **Wrong keys:** before each dump, the agent asks Relay whether it accepts the key. Accepted: the dump is sent,
  then `after_upload` applies. Refused: it is not sent, and kept (see refused dumps above). Still being looked
  up: asked again later. Relay can't tell (proxy mode, `relay.endpoint-fetch-config.enabled` off, or older than
  March 2026): the dump is sent once, and kept as with `after_upload = "keep"`, so **dumps stay on disk longer,
  for `delete_after_days`**, and need that much space. To send a kept dump again, delete its `.sent` marker.
  Xid events wait in memory (at most 1000, lost on restart) while the key is refused before the first one
  is sent. Once that check has passed, the key is not checked for Xid events again.
- **Errors:** a dump that can't be handled (disk full, no permission, Relay down) is retried
  later, for over a day when Relay is the problem, and the others go on. A bad sidecar is logged and renamed to `<name>.bad`; its dump still goes
  out, without it.
- **Temp space:** uploads are read straight from disk. Only compressing needs a temp file, at most
  about `max_upload_bytes`, in `temp_dir`. If it can't be written, the dump goes uncompressed.
- **Planted files:** only plain files are uploaded. Symlinks, hard links and pipes in the dump
  directory are ignored, because the agent may be able to read files their owner can't. A sidecar
  counts only when it has the same owner as the dump.
- **Inferred Xid:** most crashes of armed processes get no Xid from NVML (see Known limits). The agent reads
  the exception in the dump and, when no real Xid was joined, tags the event `cuda.xid` and `cuda.xid_source: inferred`.
  Only what was measured on R580, R590 and R620 is inferred, the same as in Sentry: illegal address 31, MMU
  fault 31, misaligned address 13, invalid PC 43, PC overflow 43, assert 43. An illegal instruction (or its
  encoding), invalid address space or out-of-range address gets none, because it gave different Xids.
  Every dump event has `node`, so counting bad machines needs no Xid.
- **Claiming, shared with the SDK's watcher subprocess, so nothing is sent twice:**
  1. Skip `X` if `X.uploading` (claimed) or `X.sent` (done) exists.
  2. Claim with an atomic `rename(X, X.uploading)`. Whoever's rename succeeds uploads, unless
     `X.sent` has appeared by then.
  3. On success, delete `X.uploading` and the sidecar. With `after_upload = "keep"`, write `X.sent`
     and rename it back to `X` instead. On failure, rename it back to `X` so it can be retried (under
     another name if `X` is a newer dump by then).
  4. A claim whose ctime is older than `claim_timeout_seconds` (3600 s, sentry-python's value too;
     its uploader died) is renamed back.

sentry-python implements the same claim protocol and suffixes on its side. Both make the event id from
the dump's name, so if the reply to one upload is lost and the other sends the dump again to the same
project, it stays one event.

**Sidecar fields** the agent understands. All are optional. Both sentry-python's format and a flat
one work.

```json
{
  "pid": 1234,
  "options": {"dsn": "...", "release": "...", "environment": "...", "server_name": "..."},
  "release": "...", "environment": "...", "server_name": "...",
  "user": {"username": "jing"},
  "tags": {"process.pid": "1234", "job.id": "991", "rank": "0", "gpu.uuid": "GPU-..."},
  "contexts": {"gpu": {"uuid": "GPU-..."}, "trace": {"trace_id": "..."}, "process": {"pid": 1234},
               "job": {"id": "991", "rank": 0, "local_rank": 0}},
  "reason": "on_repeat",
  "gpu_uuid": "GPU-...", "trace_id": "...", "armed_at": 1764633600.0
}
```

### Joins

Every join is by pid **and** `gpu.uuid` first (in Kubernetes many pods are pid 1, so a pid alone
proves nothing; if either side names no GPU there is no match); GPU and time are only a fallback, and an event joined that way is
tagged `cuda.join: time` (an exact one `cuda.join: pid`). When the fallback has more than one
candidate process (several live sidecars, or SDK events from several pids: ranks or workers
sharing a GPU, MPS), it picks none. The Xid is sent without that join, tagged
`cuda.join: ambiguous`, with the candidates (sidecar paths and pids, SDK event ids) in
`contexts.cuda_join`. "Same pid" means any of the process's
pids: the agent reads `NSpid` from `/proc/<pid>/status` while the process still runs, because the
kernel log names the host pid and an SDK in a container reports its in-container pid. When `NSpid`
was read, the pid list is complete, and anything with another pid is another process and never
matched, not even by time.

1. **Xid → dump sidecar.** The SDK writes the sidecar at arm time, before any crash. An Xid with
   the same pid, or else the one sidecar on the same GPU whose process could have caused it, gives
   the Xid event its trace id, user, release and job tags. "Could have" means: written before the
   Xid, its dump not claimed or `.sent`, and its process alive, or seen on the GPU, or finishing
   its dump, no more than 5 s before the Xid. A sidecar armed before its process started is a
   leftover of an earlier process with the same pid and is never taken.
2. **Dump → Xid.** A dump finishes after its Xid. The dump event gets `contexts.xid` (number,
   fault address, the Xid event's id), matched by the same pid. Without a pid match, it takes the
   Xid on the same GPU within `join.window_seconds`, but only if that is the only candidate (a
   follow-on Xid 45 doesn't count as one). With several candidates, the dump is left unjoined,
   tagged `cuda.join: ambiguous`, with the candidate Xid event ids in `contexts.cuda_join`.
3. **Xid → SDK event, through Sentry's API.** This is optional (`join.sentry_api`; needs an auth
   token with `event:read`). sentry-python tags its events `process.pid`. The agent polls the
   events API every `join.poll_seconds`, up to `join.wait_seconds`, for an error on the same
   `gpu.uuid` with one of the process's pids. Pods that share a GPU can have the same pid, so a
   process is its `server_name` and pid: the Xid's own pod is preferred, and several that remain
   are `ambiguous`. Only when a **second** poll still finds none does
   it take the event nearest the Xid's time. It always polls twice, even if `wait_seconds` is
   shorter, up to `wait_seconds + 2 × poll_seconds`. A poll that fails (timeout, HTTP error) does
   not count as a poll. Lookups run on a small thread pool, so a slow or hanging API holds back
   only the Xid waiting on it. Other Xids and dumps go out as soon as they're read, and a lookup
   still running at the cap is abandoned. The Xid event then links to the SDK event (`contexts.sdk_event` with
   `matched_on`, tags `sdk.event_id` and `cuda.join`), joins its trace, and takes its user.

## Running it

```sh
pip install '.[nvml]'                      # or: PYTHONPATH=src python3 -m sentry_gpu_agent …
SENTRY_DSN=https://<key>@o0.ingest.sentry.io/<project> \
  sentry-gpu-agent run -c config/sentry-gpu-agent.toml
sentry-gpu-agent facts                     # print the NVML inventory
sentry-gpu-agent replay kern.log           # parse recorded lines and print the events
sentry-gpu-agent replay kern.log --send --local-gpu 0   # …and send them, as if on this GPU
sentry-gpu-agent check-config -c config/sentry-gpu-agent.toml
```

- **Config:** `config/sentry-gpu-agent.toml` documents every key, with its default value.
  Environment variables win: `SENTRY_DSN`, `SENTRY_GPU_AGENT_DUMPS_DSN`, `NODE_NAME`,
  `SENTRY_ENVIRONMENT`, and `SENTRY_AUTH_TOKEN` (for the API join).
- **systemd:** `deploy/systemd/sentry-gpu-agent.service`. It runs as its own user with
  `CAP_SYSLOG` (kernel log) and `CAP_DAC_OVERRIDE` (read, rename and delete dumps in another user's
  0700 subfolder). The rest of the disk is read-only for it, except its state folder.
- **Kubernetes:** `deploy/kubernetes/daemonset.yaml` has the agent DaemonSet (unprivileged NVML
  mode by default, kmsg optional; `DAC_OVERRIDE`, for dumps in other users' folders) and an example workload pod. The pod mounts the node's dump
  directory one subdirectory per pod and sets the matching `CUDA_COREDUMP_FILE`. In Kubernetes the
  SDK's watcher dies with its container and `/tmp` is lost on restart, so the agent is the uploader
  that survives.
- **Image:** `Dockerfile`, based on `python:3.12-slim` plus `nvidia-ml-py`. The NVIDIA runtime
  mounts `libnvidia-ml.so.1`.

## Tests

```sh
pytest                # or: cd tests && PYTHONPATH=../src python3 -m unittest
```

- Standard library only. No GPU needed: NVML, `/proc` and Relay are faked.
- `tests/fixtures/dmesg/` holds 76 real kernel-log lines from public bug reports and forum
  posts, each checked verbatim against its source. They cover:
  - Xid 31 in current and older formats;
  - Xid 13 blocks;
  - Xid 43, 48, 63, 64, 74, 79, 94, 95, 109, 119, 120 and 154;
  - old drivers without `pid=`;
  - prefixes from dmesg, `dmesg -T`, ISO-8601, syslog, Talos and printk caller ids.

  One more file holds lines from our own RTX 4060 Ti test machine; see the fixture README.
- `examples/crash_workload.py` is an end-to-end workload for a real GPU: a Triton out-of-bounds
  store (Xid 31) or a device assert (Xid 43). It reports like the Phase 1 SDK integration and can
  arm a dump like Phase 3.

## Known limits

- **Few Xids while dumps are armed.** NVML reported none on R620, and on R580 and R590 only 31 (bad
  address). For the rest the dump's Xid is inferred (see above). The kernel log showed some more (13, with
  no pid), but none for an assert.
- **Dumps change the program.** A GPU crash always ends an armed process. On an H100 an armed process can
  learn of a bad write 50-100 ms late: until then it may use wrong results, and if it ends before that,
  there is no error and no dump (NVML still reports the Xid). Dumps are off unless you turn them on.
- **The sidecar of a process that has exited.** Whether it is a leftover can't be checked once the
  process is gone, because its start time is unknown.
- **Joining without a pid.** NVML-only Xids get a pid only when exactly one live process used that
  GPU recently. With several processes per GPU (MPS, or many small jobs) the pid stays empty and
  joins fall back to GPU and time (tagged `cuda.join: time`).
- **Several faults in one window.** Lines for the same GPU and Xid within the window are one event.
  Two different processes faulting on one GPU in the same second (MPS) would be merged; only a
  second fault address splits them.
- **Pid namespaces.** In Kubernetes, the pids in dump file names are the pod's own pids. The agent
  can't check them against `/proc`, which is why the DaemonSet sets `wait_for_pid_exit = false`
  and relies on the settle time. Joins map host pids to pod pids through `NSpid`, which needs
  `hostPID` and a process that is still running when the Xid arrives. If it has already exited,
  the pid list is incomplete and a join may fall back to time (`cuda.join: time`).
- **Job variables need `CAP_SYS_PTRACE`.** Without it the kernel hides `/proc/<pid>/environ`, so in
  both deployments `job.id` and `rank` come only from joins. The capability also lets the agent read
  any process's memory, so neither deployment has it.
- **Retries are in memory.** A failing Xid is retried for about 50 minutes, and at most 1000 wait. Stopping sends waiting Xids at once, without their joins, and gives
  that 5 s. What can't be sent by then is lost; there is no disk spool.
