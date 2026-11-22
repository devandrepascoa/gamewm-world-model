#!/bin/bash
# macOS GPU utilization probe for the gamewm dashboard.
# powermetrics needs root: run this script with sudo in a separate terminal.
# Writes /tmp/gamewm_gpu.json atomically once per second.
set -u
OUT="${GAMEWM_GPU_JSON:-/tmp/gamewm_gpu.json}"
while true; do
  line="$(powermetrics --samplers gpu_power -i 1000 -n 1 2>/dev/null | grep -m1 'GPU HW active residency')"
  if [ -n "$line" ]; then
    util="$(printf '%s' "$line" | sed -E 's/.*residency:[[:space:]]*([0-9]+(\.[0-9]+)?)%.*/\1/')"
    if [ -n "$util" ]; then
      util_int="${util%.*}"
      tmp="${OUT}.tmp.$$"
      printf '{"util": %s, "ts": %s}\n' "${util_int:-0}" "$(date +%s)" > "$tmp" && mv "$tmp" "$OUT"
    fi
  fi
  sleep 1
done
