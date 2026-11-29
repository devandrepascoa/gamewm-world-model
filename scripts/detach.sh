#!/bin/bash
# Launch a long-running job detached from the DSH harness (own session + nohup).
# usage: scripts/detach.sh <logfile> <command...>
set -e
log="$1"; shift
# The VAE trainer opens its process log only after it has locked and admitted the run.
if [[ ${2-} == -m && ${3-} == gamewm.train.vae96_train ]]; then
    setsid "$@" --process-log "$log" </dev/null &
else
    setsid nohup "$@" >>"$log" 2>&1 </dev/null &
    echo "detached pid $! log $log"
fi
