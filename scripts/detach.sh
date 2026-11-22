#!/bin/bash
# Launch a long-running job detached from the DSH harness (own session + nohup).
# usage: scripts/detach.sh <logfile> <command...>
set -e
log="$1"; shift
setsid nohup "$@" >"$log" 2>&1 </dev/null &
echo "detached pid $! log $log"
