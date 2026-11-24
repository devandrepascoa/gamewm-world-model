#!/usr/bin/env bash
# Supervisor for the 24h run's watchdog. The watchdog itself is a single point of failure: it died
# once already (an orphaned sleep held its lock fd), and nothing would have restarted it. This loop
# checks every 5 minutes and relaunches the watchdog if it is absent, logging each event.
SLOG=/tmp/edm96_world_supervisor.log
lock=/tmp/edm96_world_supervisor.lock
exec 8>"$lock"
flock -n 8 || { echo "supervisor already running"; exit 0; }
log() { echo "$(date -u +%FT%TZ) $*" >> "$SLOG"; }
log "supervisor start"
while true; do
  if ! pgrep -f 'edm96_world_watchdog.sh' > /dev/null; then
    if pgrep -f '[e]dm96_train' > /dev/null; then
      log "watchdog missing with trainer alive; relaunching"
      setsid nohup bash /tmp/edm96_world_watchdog.sh > /tmp/edm96_world_watch_stdout.log 2>&1 < /dev/null &
      sleep 5
      if pgrep -f 'edm96_world_watchdog.sh' > /dev/null; then log "watchdog relaunched"; else log "RELAUNCH FAILED"; fi
    else
      log "trainer gone too; nothing to supervise"
    fi
  fi
  STEP=$(tail -1 /home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm/data/ckpt/edm96_world/log.csv 2>/dev/null | cut -d, -f1)
  if [ -n "${STEP:-}" ] && [ "${STEP:-0}" -ge 150000 ]; then log "run finished at $STEP; supervisor exit"; exit 0; fi
  sleep 300 8>&-
done
