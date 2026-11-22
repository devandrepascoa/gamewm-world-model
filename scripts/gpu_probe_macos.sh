#!/bin/bash
set -u
JSON="${GAMEWM_GPU_JSON:-/var/run/gamewm/gpu.json}"
DIR="$(dirname "$JSON")"
if [ ! -d "$DIR" ]; then install -d -m 0755 "$DIR" 2>/dev/null || true; fi
TMP=""
FAILS=0
cleanup() {
  if [ -n "$TMP" ] && [ -f "$TMP" ]; then rm -f "$TMP"; fi
}
trap cleanup EXIT INT TERM
while true; do
  line="$(powermetrics --samplers gpu_power -i 1000 -n 1 2>/dev/null | grep -m1 'GPU HW active residency')"
  util=""
  if [ -n "$line" ]; then
    util="$(printf '%s' "$line" | sed -n -E 's/.*residency:[[:space:]]*([0-9]+([.][0-9]+)?)%.*/\1/p')"
  fi
  ok=0
  case "$util" in
    ''|*[!0-9.]*) ok=0 ;;
    *) awk -v v="$util" 'BEGIN{exit !(v>=0 && v<=100)}' && ok=1 ;;
  esac
  now="$(date +%s)"
  if [ "$ok" = "1" ]; then
    util_int="${util%.*}"
    TMP="$(mktemp "$DIR/.gpu.XXXXXX" 2>/dev/null)" || { TMP=""; sleep 1; continue; }
    printf '{"util": %s, "ts": %s, "fails": %s}\n' "${util_int:-0}" "$now" "$FAILS" > "$TMP"
    chmod 0644 "$TMP" 2>/dev/null || true
    mv -f "$TMP" "$JSON" 2>/dev/null || true
    TMP=""
    FAILS=0
  else
    FAILS=$((FAILS + 1))
    if [ "$FAILS" -ge 3 ]; then
      TMP="$(mktemp "$DIR/.gpu.XXXXXX" 2>/dev/null)" || { TMP=""; sleep 1; continue; }
      printf '{"error": "parse", "fails": %s, "ts": %s}\n' "$FAILS" "$now" > "$TMP"
      chmod 0644 "$TMP" 2>/dev/null || true
      mv -f "$TMP" "$JSON" 2>/dev/null || true
      TMP=""
      echo "gpu_probe: failed to parse GPU active residency ${FAILS} times" >&2
    fi
  fi
  sleep 1
done
