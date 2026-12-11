#!/bin/sh
# Create the bad-node and hardware-Xid alerts for the project that receives Xid events, and a
# dashboard of GPU machines for that project and any others that receive crashes.
#
#   SENTRY_AUTH_TOKEN=... ./create-alert-rules.sh https://sentry.io my-org <project id> [<crash project id> ...]
#
# Uses the workflow (alerts) API; the legacy /projects/.../rules/ endpoint is gone on current
# Sentry. The token needs alerts:write and org:read (and dashboard:write
# where the organization uses granular scopes). Each workflow is attached to the project's
# "issue_stream" detector. An alert or dashboard that is already there is kept as it is.
#
# Each Xid event's fingerprint is per node and Xid number (["gpu-xid", node, xid]), so "unique
# users per issue" in the bad-node alert is "job owners hit on this node".
set -eu
base="${1:?sentry url}"; org="${2:?org slug}"; project="${3:?project id}"
shift 2
here="$(cd "$(dirname "$0")" && pwd)"
: "${SENTRY_AUTH_TOKEN:?set SENTRY_AUTH_TOKEN}"
auth="Authorization: Bearer $SENTRY_AUTH_TOKEN"
detector=$(curl -fsS -H "$auth" "$base/api/0/organizations/$org/detectors/?project=$project" |
  python3 -c 'import json,sys; print(next(d["id"] for d in json.load(sys.stdin) if d["type"]=="issue_stream"))')
# keep <workflow|dashboard> <file> <name|title> <query format> [<curl option> ...]: succeeds if it is already there
keep() {
  kind=$1 key=$3 format=$4
  name=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$here/$2" "$key")
  shift 4
  found=$(curl -fsS -G -H "$auth" "$base/api/0/organizations/$org/${kind}s/" -d per_page=100 "$@" \
    --data-urlencode "query=$(printf "$format" "$name")" |
    python3 -c '
import json, re, sys
key, name, project = sys.argv[1:]
for r in json.load(sys.stdin):
    projects = r.get("projects")  # a dashboard with none, or with -1, covers every project
    # Sentry renames a second dashboard of the same title to "<title> copy" or "<title> copy <n>".
    if re.fullmatch(re.escape(name) + r"( copy( \d+)?)?", r[key]) and (
        not projects or {-1, int(project)} & set(projects)
    ):
        print(r["id"], r[key])
        break
' "$key" "$name" "$project") || exit 1
  [ -n "$found" ] && echo "$kind $found: already there, kept"
}
for wf in bad-node-workflow.json hardware-xid-workflow.json; do
  if keep workflow "$wf" name 'name:"%s"' -d "project=$project"; then continue; fi
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); d["detectorIds"]=[int(sys.argv[2])]; print(json.dumps(d))' \
    "$here/$wf" "$detector" |
  curl -fsS -X POST "$base/api/0/organizations/$org/workflows/" -H "$auth" \
    -H 'Content-Type: application/json' --data-binary @- |
  python3 -c 'import json,sys; r=json.load(sys.stdin); print("workflow", r["id"], r["name"])'
done
if keep dashboard gpu-machines-dashboard.json title %s; then exit 0; fi
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); d["projects"]=[int(p) for p in sys.argv[2:]]; print(json.dumps(d))' \
  "$here/gpu-machines-dashboard.json" "$@" |
curl -fsS -X POST "$base/api/0/organizations/$org/dashboards/" -H "$auth" \
  -H 'Content-Type: application/json' --data-binary @- |
python3 -c 'import json,sys; r=json.load(sys.stdin); print("dashboard", r["id"], r["title"])'
