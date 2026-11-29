#!/usr/bin/env bash
# Resume-only watchdog for the goal-v6 transformer run.
R=/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
WLOG=/tmp/dit96_v6_watch.log
OUT="$R/data/ckpt/dit96_v6"
PAT='[d]it96_train'
INTERVAL=${WATCH_INTERVAL:-300}
exec 9>/tmp/dit96_v6_watch.lock
flock -n 9 || { echo "watchdog already running"; exit 0; }
log() { echo "$(date -u +%FT%TZ) $*" >> "$WLOG"; }
log "watchdog start"
while true; do
  STEP=$(tail -1 "$OUT/log.csv" 2>/dev/null | cut -d, -f1)
  TEMP=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader 2>/dev/null | tr -d ' ')
  PID=$(pgrep -f "$PAT" | head -1)
  AGE=999999
  if [ -f "$OUT/log.csv" ]; then
    MT=$(stat -c %Y "$OUT/log.csv" 2>/dev/null || echo 0); AGE=$(( $(date +%s) - MT ))
  fi
  if [ -z "${PID:-}" ] && [ "$AGE" -lt 120 ]; then
    log "trainer missing but log.csv ${AGE}s old; assuming restart in progress"
  elif [ -z "${PID:-}" ]; then
    if [ -n "${STEP:-}" ] && [ "${STEP:-0}" -ge 1000000 ]; then log "finished at ${STEP}; not resuming"; exit 0; fi
    log "trainer gone at step ${STEP:-?}; resuming"
    GAMEWM_ROOT="$R/data/mix_l16" PYTHONPATH=/tmp/gw-edm96/src "$R/scripts/detach.sh" /tmp/dit96_v6_resume.log \
      "$R/.venv/bin/python" -m gamewm.train.dit96_train --steps 1000000 \
      --lr 2e-4 --lr-warmup-steps 5000 --lr-min-frac 0.1 --micro-batch 4 --grad-accum 2 \
      --mirror-prob 0.5 --strata-weights 0.30,0.20,0.30,0.20 \
      --ckpt-every 10000 --val-every 2500 \
      --probe-every 500 --probe-data "$R/data/holdout_cov,$R/data/supertux_l1_96_cov_v7" \
      --out "$OUT" --resume >> "$WLOG" 2>&1
    sleep 30
    log "resume launched pid=$(pgrep -f "$PAT" | head -1)"
  elif [ -n "${TEMP:-}" ] && [ "${TEMP:-0}" -ge 83 ]; then
    log "WARN temp=${TEMP}C step=${STEP:-?}"
  else
    log "ok pid=$PID step=${STEP:-?} temp=${TEMP:-?}C"
  fi
  sleep "$INTERVAL" 9>&-
done
