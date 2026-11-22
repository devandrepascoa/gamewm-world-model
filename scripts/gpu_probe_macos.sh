#!/bin/bash
set -u
JSON="/var/run/gamewm/gpu.json"
DIR="/var/run/gamewm"
OWNER_PID="${1:-0}"
case "$OWNER_PID" in
  ''|*[!0-9]*) echo "gpu_probe: invalid owner pid '$OWNER_PID'; watchdog disabled" >&2; OWNER_PID=0 ;;
esac
TMP=""
FAILS=0
fail_exit() {
  echo "gpu_probe: $*" >&2
  if [ -n "$TMP" ] && [ -f "$TMP" ]; then rm -f "$TMP"; fi
  exit 1
}
cleanup() {
  if [ -n "$TMP" ] && [ -f "$TMP" ]; then rm -f "$TMP"; fi
}
trap 'cleanup; exit 0' INT TERM
trap cleanup EXIT
setup_dir() {
  if [ -L "$DIR" ]; then fail_exit "runtime dir is a symlink: $DIR"; fi
  if [ -d "$DIR" ]; then
    if [ "$(uname -s)" = "Darwin" ]; then
      owner="$(stat -f '%Su' "$DIR")"
      mode="$(stat -f '%Lp' "$DIR")"
    else
      owner="$(stat -c '%U' "$DIR")"
      mode="$(stat -c '%a' "$DIR")"
    fi
    if [ "$owner" != "root" ]; then fail_exit "runtime dir not owned by root: $DIR ($owner)"; fi
    if [ $((0$mode & 022)) -ne 0 ]; then fail_exit "runtime dir is group/world-writable: $DIR ($mode)"; fi
  else
    install -d -m 0755 -o root -g wheel "$DIR" 2>/dev/null || install -d -m 0755 "$DIR" 2>/dev/null || fail_exit "cannot create $DIR"
  fi
}
publish() {
  payload="$1"
  TMP="$(mktemp "$DIR/.gpu.XXXXXX" 2>/dev/null)" || fail_exit "mktemp failed in $DIR"
  printf '%s\n' "$payload" > "$TMP" || fail_exit "write failed in $DIR"
  chmod 0644 "$TMP" 2>/dev/null || fail_exit "chmod failed in $DIR"
  mv -f "$TMP" "$JSON" 2>/dev/null || fail_exit "publish rename failed in $DIR"
  TMP=""
}
setup_dir
while true; do
  if [ "$OWNER_PID" != "0" ] && ! kill -0 "$OWNER_PID" 2>/dev/null; then
    cleanup; exit 0
  fi
  sample="$(powermetrics --samplers gpu_power,thermal -i 1000 -n 1 2>/dev/null)"
  line="$(printf '%s' "$sample" | grep -m1 'GPU HW active residency')"
  power="$(printf '%s' "$sample" | grep -m1 -E 'GPU Power:' | sed -n -E 's/.*GPU Power:[[:space:]]*([0-9]+).*/\1/p')"
  thermal="$(printf '%s' "$sample" | grep -m1 -E 'pressure level' | sed -n -E 's/.*pressure level:[[:space:]]*([A-Za-z]+).*/\1/p')"
  util=""
  if [ -n "$line" ]; then
    util="$(printf '%s' "$line" | sed -n -E 's/.*residency:[[:space:]]*([0-9]+([.][0-9]+)?)%.*/\1/p')"
  fi
  now="$(date +%s)"
  ok=0
  case "$util" in
    ''|*[!0-9.]*) ok=0 ;;
    *) awk -v v="$util" 'BEGIN{exit !(v>=0 && v<=100)}' && ok=1 ;;
  esac
  if [ "$ok" = "1" ]; then
    util_int="${util%.*}"
    publish "{\"util\": ${util_int:-0}, \"gpu_mw\": ${power:-null}, \"thermal\": \"${thermal:-unknown}\", \"ts\": $now, \"fails\": $FAILS}"
    FAILS=0
  else
    FAILS=$((FAILS + 1))
    if [ "$FAILS" -ge 3 ]; then
      publish "{\"error\": \"parse\", \"fails\": $FAILS, \"ts\": $now}"
      echo "gpu_probe: failed to parse GPU active residency (${FAILS} times)" >&2
    fi
  fi
  sleep 1
done
