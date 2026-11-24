#!/usr/bin/env bash
# Supervisor for the reversal run's watchdog: relaunch it if it dies, log every event.
SLOG=/tmp/edm96_rev_supervisor.log
exec 8>/tmp/edm96_rev_supervisor.lock
flock -n 8 || { echo "supervisor already running"; exit 0; }
log() { echo "$(date -u +%FT%TZ) $*" >> "$SLOG"; }
log "supervisor start"
while true; do
  if ! pgrep -f 'edm96_rev_watchdog.sh' > /dev/null; then
    if pgrep -f '[e]dm96_train' > /dev/null; then
      log "watchdog missing with trainer alive; relaunching"
      setsid nohup bash /tmp/edm96_rev_watchdog.sh > /tmp/edm96_rev_watch_stdout.log 2>&1 < /dev/null &
      sleep 5
      pgrep -f 'edm96_rev_watchdog.sh' > /dev/null && log "watchdog relaunched" || log "RELAUNCH FAILED"
    fi
  fi
  STEP=$(tail -1 /home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm/data/ckpt/edm96_rev/log.csv 2>/dev/null | cut -d, -f1)
  if [ -n "${STEP:-}" ] && [ "${STEP:-0}" -ge 150000 ]; then log "run finished at $STEP; exit"; exit 0; fi
  sleep 300 8>&-
done
