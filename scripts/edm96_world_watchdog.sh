#!/usr/bin/env bash
# 5-minute watchdog for the 24h world-coverage run: liveness, temperature, resume-only.
R=/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
TLOG=/tmp/edm96_world.log
WLOG=/tmp/edm96_world_watch.log
OUT="$R/data/ckpt/edm96_world"
STEP_TOTAL=150000
INTERVAL=${WATCH_INTERVAL:-300}
exec 9>/tmp/edm96_world_watch.lock
flock -n 9 || { echo "watchdog already running"; exit 0; }
log() { echo "$(date -u +%FT%TZ) $*" >> "$WLOG"; }
log "watchdog start interval=${INTERVAL}s"
while true; do
  STEP=$(tail -1 "$OUT/log.csv" 2>/dev/null | cut -d, -f1)
  TEMP=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader 2>/dev/null | tr -d ' ')
  PID=$(pgrep -f '[e]dm96_train --steps 150000' | head -1)
  # guard: never resume while something is still writing the run (a manual restart in progress).
  # Without this the watchdog raced a manual stop/resume and two trainers were spawned.
  AGE=999999
  if [ -f "$OUT/log.csv" ]; then
    MT=$(stat -c %Y "$OUT/log.csv" 2>/dev/null || echo 0)
    NOW=$(date +%s)
    AGE=$(( NOW - MT ))
  fi
  if [ -z "${PID:-}" ] && [ "$AGE" -lt 120 ]; then
    log "trainer missing but log.csv is ${AGE}s old; assuming a restart is in progress"
  elif [ -z "${PID:-}" ]; then
    if [ -n "${STEP:-}" ] && [ "${STEP:-0}" -ge "$STEP_TOTAL" ]; then
      log "finished at step ${STEP}/${STEP_TOTAL}; not resuming"
      exit 0
    fi
    log "trainer gone at step ${STEP:-?}; resuming"
    GAMEWM_ROOT="$R/data/mix_l9" PYTHONPATH=/tmp/gw-edm96/src "$R/scripts/detach.sh" /tmp/edm96_world_resume.log \
      "$R/.venv/bin/python" -m gamewm.train.edm96_train --steps 150000 --lr 2e-4 --gen-frac 0 \
      --feedback-frac 1.0 --history-corrupt-prob 0.375 --pair-frac 0.45 \
      --stratified-sample --strata-weights 0.30,0.20,0.30,0.20 \
      --ckpt-every 10000 --val-every 2500 --media-every 2000 --media-contexts 5 \
      --out "$OUT" --resume --allow-config-change >> "$WLOG" 2>&1
    sleep 30
    NEWPID=$(pgrep -f '[e]dm96_train --steps 150000' | head -1)
    log "resume launched pid=${NEWPID:-FAILED}"
  elif [ -n "${TEMP:-}" ] && [ "${TEMP:-0}" -ge 83 ]; then
    log "WARN temp=${TEMP}C step=${STEP:-?}"
  else
    log "ok pid=$PID step=${STEP:-?}/${STEP_TOTAL} temp=${TEMP:-?}C"
  fi
  sleep "$INTERVAL" 9>&-
done
