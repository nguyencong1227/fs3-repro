#!/usr/bin/env bash
# guard.sh <lệnh...> : chạy lệnh, dừng an toàn (exit 99) nếu MemAvailable < MIN_AVAIL_GB (mặc định 8 GB).
# Ví dụ: bash scripts/guard.sh fs3 exp configs/table4_bot.yaml --only bot_auth
MIN=${MIN_AVAIL_GB:-8}
"$@" & P=$!
while kill -0 $P 2>/dev/null; do
  A=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "$A" -lt "$MIN" ]; then echo "LOWMEM avail=${A}G -> dừng $P" >&2; kill -TERM $P; sleep 5; kill -KILL $P 2>/dev/null; exit 99; fi
  sleep 20
done
wait $P
