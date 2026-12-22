#!/usr/bin/env bash
# 离线验证客户端实参和 all_metrics.tsv, 不依赖 SGLang 或 GPU。
set -euo pipefail
script="$(cd "$(dirname "$0")/.." && pwd)/prefill_sla_bench.sh"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
export REAL_PYTHON="${PYTHON_BIN:-python3}" PYTHON_BIN=mock_python
export PEAK_SAMPLING=0 GROUP=test PARALLEL_CONFIG=test SLA_ENABLE=0
export CALLS="$tmp/calls"

curl() { :; }
sleep() { :; }
column() { :; }
mock_python() {
  case "$1" in
    -c) [[ "$2" == 'from sglang.'* ]] && return 0 ;;
    */prefix_hit.py)
      [[ "$2" == --help ]] && return 0
      local mc=- np rate output rps=10 ttft=1500
      while (( $# )); do
        case "$1" in
          --max-concurrency) mc=$2 ;;
          --num-prompts) np=$2 ;;
          --request-rate) rate=$2 ;;
          --output-file) output=$2 ;;
        esac
        shift
      done
      echo "$np $mc $rate" >> "$CALLS"
      # 最佳档设在中间, 只有限速回测才满足 1s SLA。
      [[ "$mc" == 32 ]] && rps=20
      [[ "$rate" == inf ]] || ttft=500
      printf '{"completed":%s,"request_throughput":%s,"mean_ttft_ms":%s}\n' \
        "$np" "$rps" "$ttft" > "$output"
      return 0 ;;
  esac
  "$REAL_PYTHON" "$@"
}
export -f curl sleep column mock_python

bash "$script" --quiet --case 4k,1,0 --np-list 8,16,32,64,128 --np-mult 4 \
  --sla-targets 1 --max-trials 1 --run-id ladder
diff -u - "$CALLS" <<'EXPECTED'
32 8 inf
64 16 inf
128 32 inf
256 64 inf
512 128 inf
128 32 20.0
EXPECTED
awk -F '\t' 'NR>1 {print $2,$3,$9,$10}' all_result/sla_ladder_*/all_metrics.tsv > rows
diff -u - rows <<'EXPECTED'
prefill scan 32 8
prefill scan 64 16
prefill scan 128 32
prefill scan 256 64
prefill scan 512 128
prefill backtest 128 32
EXPECTED

: > "$CALLS"
bash "$script" --quiet --case 4k,1,0 --case 4k,16,0 --np-list 8 --max-concurrency 8 --run-id defaults
bash "$script" --quiet --case 4k,1,0 --case 4k,16,0 --np-list 8 --np-mult 2 --run-id mixed
diff -u - "$CALLS" <<'EXPECTED'
8 - inf
24 8 inf
16 8 inf
8 - inf
EXPECTED

expect_invalid() {
  if bash "$script" --dry-run --case 4k,1,0 "$@" > invalid.log 2>&1; then
    echo "unexpected success for $*" >&2
    exit 1
  fi
  grep -q '\[ERROR\]' invalid.log
}
for mult in 0 -1 1.5 bad; do
  expect_invalid --np-list 8 --np-mult "$mult"
done
expect_invalid --np-list 8,0 --np-mult 4
expect_invalid --np-list 8 --np-mult 4 --max-concurrency=16
echo 'prefill np-mult OK'
