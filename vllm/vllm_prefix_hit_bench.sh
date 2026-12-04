#!/usr/bin/env bash
# ============================================================
# vLLM prefix 命中率容量测试 (对齐 sglang/gsp_prefix_bench.sh)
#
# 用 vLLM 官方 `vllm bench serve` + random 数据集的
# --random-prefix-len 实现 token 级可控命中率, 支持输出 > 1。
# 命中率实测来自 /metrics 的 prefix_cache_{hits,queries}_total delta,
# 口径与 sglang --cache-report 一致 (cached_tokens / prompt_tokens)。
#
# 用法:
#   bash vllm/vllm_prefix_hit_bench.sh \
#     --case '16k,1k,90,mean_ttft_ms,3|5,mean_tpot_ms,30' \
#     --case '32k,1,80,mean_ttft_ms,5,mean_tpot_ms,50' --plot
#   bash vllm/vllm_prefix_hit_bench.sh --case '4k,512,90' --dry-run
#
# 并发 (case 第 8 字段, --max-concurrency):
#   --case '64k,1,90,,,,,4'      固定 4
#   --case '64k,1,90,,,,,4|6|8'  列表, 逐个跑, case_name 会带 _c4/_c6/_c8 后缀
#   留空则继承 VLLM_MAX_CONCURRENCY; 两者都空时 vllm bench 不设上限,
#   request_rate=inf 会让 num_prompts 个请求一次性并发, 长上下文要先算 KV 余量。
# ============================================================

set -uo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
METRICS_PY="${script_dir}/vllm_prefix_metrics.py"
SUMMARY_PY="${script_dir}/vllm_prefix_summary.py"
PLOT_PY="${script_dir}/vllm_prefix_plot.py"

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
MODEL="${MODEL:-qwen3-8b}"
TOKENIZER="${TOKENIZER:-/model/Qwen3-8B}"
TOKEN_UNIT="${TOKEN_UNIT:-1024}"
SEED="${SEED:-42}"

VLLM_NUM_PROMPTS="${VLLM_NUM_PROMPTS:-512}"
VLLM_COLD_MISSES="${VLLM_COLD_MISSES:-4}"       # 首批并发冷 miss 数 (对齐 sglang GSP_CACHE_MISS_REQUESTS_PER_GROUP)
VLLM_BLOCK_SIZE="${VLLM_BLOCK_SIZE:-}"          # 留空则从 /metrics 自动读取
VLLM_PAGE_ALIGN="${VLLM_PAGE_ALIGN:-1}"
VLLM_MAX_CONCURRENCY="${VLLM_MAX_CONCURRENCY:-}"
VLLM_REQUEST_RATES="${VLLM_REQUEST_RATES:-}"
VLLM_RATE_STEP="${VLLM_RATE_STEP:-0.1}"
VLLM_HIT_TOLERANCE="${VLLM_HIT_TOLERANCE:-1.5}"
VLLM_AUTO_CALIBRATE="${VLLM_AUTO_CALIBRATE:-1}"
VLLM_CALIBRATION_MAX_ITERS="${VLLM_CALIBRATION_MAX_ITERS:-2}"
VLLM_TARGET_DURATION_S="${VLLM_TARGET_DURATION_S:-60}"
VLLM_STOP_ON_SLA="${VLLM_STOP_ON_SLA:-1}"
VLLM_IGNORE_EOS="${VLLM_IGNORE_EOS:-1}"         # 保证 output>1 时长度确定
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
NODE_HOSTNAME="${NODE_HOSTNAME:-$(hostname 2>/dev/null || printf unknown)}"
RUN_STARTED_AT="${RUN_STARTED_AT:-$(date +%Y-%m-%dT%H:%M:%S%z)}"
SCRIPT_COMMIT="$(git -C "${script_dir}/.." rev-parse --short HEAD 2>/dev/null || true)"

out_dir="./all_result/bench_vllm_prefix_hit_${RUN_ID}"
log_dir="${out_dir}/logs"
trials_csv="${out_dir}/vllm_prefix_trials.csv"
summary_tsv="${out_dir}/vllm_prefix_summary.tsv"
plot_requested=1
plot_cell="rps"
dry_run=0
run_failure=0
declare -a CASES=()

log()  { echo "[INFO]  $(date '+%F %T') $*"; }
warn() { echo "[WARN]  $(date '+%F %T') $*"; }
die()  { echo "[ERROR] $(date '+%F %T') $*" >&2; exit "${2:-1}"; }

usage() { awk '/^# ={10,}/{c++; next} c==1{sub(/^# ?/,""); print} c>1{exit}' "$0"; exit 0; }

while (( $# > 0 )); do
  case "$1" in
    --case)        CASES+=("$2"); shift 2 ;;
    --case=*)      CASES+=("${1#*=}"); shift ;;
    --plot)        plot_requested=1; shift ;;
    --no-plot)     plot_requested=0; shift ;;
    --cell)        plot_cell="$2"; shift 2 ;;
    --cell=*)      plot_cell="${1#*=}"; shift ;;
    --dry-run)     dry_run=1; shift ;;
    -h|--help|help) usage ;;
    *) die "未知参数: $1 (用 --help 查看)" 2 ;;
  esac
done

(( ${#CASES[@]} )) || die "至少需要一个 --case (用 --help 查看格式)"
case "${plot_cell}" in
  rps|input_throughput) ;;
  *) die "--cell 仅支持 rps|input_throughput" ;;
esac

tokens_from_k() {
  local v="${1,,}"
  case "$v" in
    *k) echo $(( ${v%?} * TOKEN_UNIT )) ;;
    *m) echo $(( ${v%?} * TOKEN_UNIT * TOKEN_UNIT )) ;;
    ''|*[!0-9]*) die "非法长度: $1" ;;
    *) echo "$v" ;;
  esac
}

sanitize_slug() { local s="$1"; s="${s//./p}"; s="${s//\//_}"; printf '%s' "$s"; }

write_run_metadata() {
  mkdir -p "${out_dir}"
  "${PYTHON_BIN}" - "${out_dir}/run_metadata.json" \
    "${RUN_STARTED_AT}" "${BASE_URL}" "${MODEL}" "${TOKENIZER}" "${NODE_HOSTNAME}" \
    "${VLLM_BLOCK_SIZE}" "${VLLM_NUM_PROMPTS}" "${VLLM_COLD_MISSES}" "${SCRIPT_COMMIT}" <<'PY'
import json, os, sys, tempfile
(path, started, url, model, tok, host, block, np, misses, commit) = sys.argv[1:]
keys = ("VLLM_", "TOKEN_UNIT", "MODEL", "TOKENIZER", "BASE_URL", "SEED")
env = {k: v for k, v in os.environ.items() if k.startswith(keys)}
data = {"started_at": started, "base_url": url, "model": model, "tokenizer": tok,
        "node_hostname": host, "block_size": block, "num_prompts": np,
        "cold_misses": misses, "script_commit": commit, "environment": env}
parent = os.path.dirname(os.path.abspath(path))
fd, tmp = tempfile.mkstemp(prefix=".meta.", dir=parent, text=True)
with os.fdopen(fd, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
os.replace(tmp, path)
PY
}

detect_block_size() {
  [[ -n "${VLLM_BLOCK_SIZE}" ]] && return 0
  local info
  info="$("${PYTHON_BIN}" "${METRICS_PY}" parse-metrics /dev/stdin 2>/dev/null <<<"$(curl -fsS --max-time 10 "${BASE_URL}/metrics" 2>/dev/null)"
)"
  local bs
  bs="$(printf '%s' "${info}" | "${PYTHON_BIN}" -c 'import json,sys; d=json.load(sys.stdin); print(d.get("block_size") or "")' 2>/dev/null)"
  if [[ "${bs}" =~ ^[1-9][0-9]*$ ]]; then
    VLLM_BLOCK_SIZE="${bs}"
    log "自动识别 block_size=${VLLM_BLOCK_SIZE} (source=/metrics)"
  else
    VLLM_BLOCK_SIZE=16
    warn "/metrics 未识别 block_size, 回退使用 ${VLLM_BLOCK_SIZE}"
  fi
}

# 反推 prefix/context 长度: P = H*N*L/(N-M), 按 block 对齐
derive_lengths() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" "$5" "$6" <<'PY' | tr -d '\r'
import math, sys
length, hit_pct, num_prompts, cold_misses, block_size, page_align = (
    int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]),
    int(sys.argv[4]), int(sys.argv[5]), sys.argv[6] == "1")
if abs(hit_pct) < 1e-12:
    print(0, length, "0.000000", "0.000000"); raise SystemExit(0)
if num_prompts <= cold_misses:
    raise SystemExit("num_prompts must be > cold_misses")
desired = (hit_pct / 100.0) * num_prompts * length / (num_prompts - cold_misses)
if desired >= length:
    raise SystemExit("target hit rate cannot fit; increase num_prompts or reduce cold_misses")
rounded = int(math.floor(desired + 0.5))
prefix = rounded
if page_align and block_size > 1:
    floor_len = max(1, (rounded // block_size) * block_size)
    ceil_len = min(length - 1, ((rounded + block_size - 1) // block_size) * block_size)
    floor_hit = 100.0 * (num_prompts - cold_misses) * floor_len / (num_prompts * length)
    ceil_hit = 100.0 * (num_prompts - cold_misses) * ceil_len / (num_prompts * length)
    prefix = floor_len
    if abs(floor_hit - hit_pct) > 1.5 and 0 < ceil_len < length:
        prefix = ceil_len
context = length - prefix
if prefix <= 0 or context <= 0:
    raise SystemExit("target hit rate cannot produce positive prefix/context lengths")
theory = 100.0 * (num_prompts - cold_misses) * prefix / (num_prompts * length)
requested = 100.0 * (num_prompts - cold_misses) * rounded / (num_prompts * length)
print(prefix, context, f"{theory:.6f}", f"{requested:.6f}")
PY
}

parse_case() {
  local raw="$1"
  IFS=',' read -r in_s out_s hit_s ttft_metric ttft_targets tpot_metric tpot_target conc <<< "${raw}"
  [[ -n "${in_s}" && -n "${out_s}" && -n "${hit_s}" ]] || die "case 至少需要 INPUT,OUTPUT,HIT: $raw"
  CASE_INPUT_RAW="${in_s}"; CASE_OUTPUT_RAW="${out_s}"
  CASE_INPUT_LEN="$(tokens_from_k "${in_s}")"
  CASE_OUTPUT_LEN="$(tokens_from_k "${out_s}")"
  CASE_HIT_PCT="${hit_s}"
  CASE_TTFT_METRIC="${ttft_metric:-mean_ttft_ms}"
  CASE_TTFT_TARGETS="${ttft_targets:-}"
  CASE_TPOT_METRIC="${tpot_metric:-mean_tpot_ms}"
  CASE_TPOT_TARGET="${tpot_target:-}"
  CASE_CONCURRENCY="${conc:-${VLLM_MAX_CONCURRENCY:-}}"
  CASE_ID="$(sanitize_slug "in${in_s}_out${out_s}_hit${hit_s}")"
  CASE_NO_SHARED_PREFIX=0
  if awk "BEGIN{exit !(${CASE_HIT_PCT} <= 0)}"; then
    CASE_NO_SHARED_PREFIX=1
  fi
}

set_case_config() {
  local prompts="$1"
  if (( CASE_NO_SHARED_PREFIX == 1 )); then
    CASE_PREFIX_LEN=0
    CASE_CONTEXT_LEN="${CASE_INPUT_LEN}"
    CASE_THEORY_HIT="0.000000"
  else
    local lengths
    lengths="$(derive_lengths "${CASE_INPUT_LEN}" "${CASE_HIT_PCT}" "${prompts}" \
      "${VLLM_COLD_MISSES}" "${VLLM_BLOCK_SIZE}" "${VLLM_PAGE_ALIGN}")" || return 1
    read -r CASE_PREFIX_LEN CASE_CONTEXT_LEN CASE_THEORY_HIT _ <<< "${lengths}"
  fi
  CASE_NUM_PROMPTS="${prompts}"
}

build_bench_command() {
  local request_rate="$1"
  cmd=(
    vllm bench serve
    --backend openai --base-url "${BASE_URL}" --model "${MODEL}"
    --tokenizer "${TOKENIZER}"
    --num-prompts "${CASE_NUM_PROMPTS}"
    --request-rate "${request_rate}"
    --disable-tqdm
    --percentile-metrics ttft,tpot,itl,e2el
    --metric-percentiles 95,99
  )
  if (( CASE_NO_SHARED_PREFIX == 1 )); then
    cmd+=(--dataset-name random --random-input-len "${CASE_INPUT_LEN}"
          --random-output-len "${CASE_OUTPUT_LEN}" --random-range-ratio 0)
  else
    cmd+=(--dataset-name random --random-prefix-len "${CASE_PREFIX_LEN}"
          --random-input-len "${CASE_CONTEXT_LEN}"
          --random-output-len "${CASE_OUTPUT_LEN}" --random-range-ratio 0)
  fi
  if (( VLLM_IGNORE_EOS )); then
    cmd+=(--ignore-eos)
  fi
  [[ -n "${CASE_CONCURRENCY}" ]] && cmd+=(--max-concurrency "${CASE_CONCURRENCY}")
  [[ -n "${VLLM_EXTRA_ARGS}" ]] && cmd+=(${VLLM_EXTRA_ARGS})
}

trial_log_path() {
  local request_rate="$1" phase="$2" rate_slug suffix=""
  rate_slug="$(sanitize_slug "${request_rate}")"
  [[ -n "${rate_slug}" ]] || rate_slug="zero"
  case "${phase}" in
    baseline|calibration|duration_probe|descending) ;;
    *) suffix="__${phase}" ;;
  esac
  printf '%s/%s__p%s__rate_%s%s.log\n' "${log_dir}" "${CASE_ID}" \
    "${CASE_NUM_PROMPTS}" "${rate_slug}" "${suffix}"
}

append_trial_row() {
  local request_rate="$1" phase="$2" log_file="$3" exit_code="$4" metrics_json="$5" hit_json="$6"
  mkdir -p "${out_dir}"
  "${PYTHON_BIN}" "${METRICS_PY}" append-trial \
    "${trials_csv}" "${CASE_ID}" "${CASE_INPUT_RAW}" "${CASE_OUTPUT_RAW}" \
    "${CASE_HIT_PCT}" "${CASE_PREFIX_LEN}" "${CASE_CONTEXT_LEN}" "${CASE_NUM_PROMPTS}" \
    "${VLLM_COLD_MISSES}" "${VLLM_BLOCK_SIZE}" "${CASE_THEORY_HIT}" \
    "${CASE_TTFT_METRIC}" "${CASE_TTFT_TARGETS}" "${CASE_TPOT_METRIC}" "${CASE_TPOT_TARGET}" \
    "${request_rate}" "${phase}" "${CASE_CONCURRENCY:-}" "${log_file}" "${exit_code}" \
    "${metrics_json}" "${hit_json}"
}

capture_metrics() { curl -fsS --max-time 15 "${BASE_URL}/metrics" 2>/dev/null; }

run_trial() {
  local request_rate="$1" phase="$2"
  local log_file exit_file exit_code metrics_json hit_json before after
  log_file="$(trial_log_path "${request_rate}" "${phase}")"
  exit_file="${log_file}.exitcode"
  mkdir -p "${log_dir}"

  if (( dry_run )); then
    build_bench_command "${request_rate}"
    printf '[DRY-RUN CMD]'; printf ' %q' "${cmd[@]}"; printf '\n'
    return 0
  fi

  if [[ -s "${log_file}" && -f "${exit_file}" && "$(<"${exit_file}")" == "0" ]]; then
    log "[SKIP] ${CASE_ID} rate=${request_rate} phase=${phase}"
    metrics_json="$("${PYTHON_BIN}" "${METRICS_PY}" parse-log "${log_file}")"
    before="${log_file}.metrics_before"; after="${log_file}.metrics_after"
    hit_json="$("${PYTHON_BIN}" "${METRICS_PY}" hit-rate "${before}" "${after}")"
    append_trial_row "${request_rate}" "${phase}" "${log_file}" 0 "${metrics_json}" "${hit_json}"
    return 0
  fi

  build_bench_command "${request_rate}"
  echo
  log "CASE=${CASE_ID} RATE=${request_rate} PHASE=${phase}"
  printf '[CMD]'; printf ' %q' "${cmd[@]}"; printf '\n'

  before="${log_file}.metrics_before"
  after="${log_file}.metrics_after"
  capture_metrics > "${before}" || true
  "${cmd[@]}" 2>&1 | tee -a "${log_file}"
  exit_code="${PIPESTATUS[0]}"
  capture_metrics > "${after}" || true
  (( exit_code != 0 )) && run_failure=1
  printf '%s\n' "${exit_code}" > "${exit_file}"

  metrics_json="$("${PYTHON_BIN}" "${METRICS_PY}" parse-log "${log_file}")"
  hit_json="$("${PYTHON_BIN}" "${METRICS_PY}" hit-rate "${before}" "${after}")"
  append_trial_row "${request_rate}" "${phase}" "${log_file}" "${exit_code}" \
    "${metrics_json}" "${hit_json}"
  return 0
}

read_actual_hit_rate() {
  "${PYTHON_BIN}" "${METRICS_PY}" parse-log "$1" >/dev/null 2>&1 || true
  local before="$1.metrics_before" after="$1.metrics_after"
  "${PYTHON_BIN}" "${METRICS_PY}" hit-rate "${before}" "${after}" 2>/dev/null | \
    "${PYTHON_BIN}" -c 'import json,sys; d=json.load(sys.stdin); print(f"{d[\"hit_rate_pct\"]:.4f}" if d.get("hit_rate_pct") is not None else "")' 2>/dev/null
}

read_metric() {
  local log_file="$1" key="$2"
  "${PYTHON_BIN}" "${METRICS_PY}" parse-log "${log_file}" 2>/dev/null | \
    "${PYTHON_BIN}" -c 'import json,sys; d=json.load(sys.stdin); v=d.get(sys.argv[1],""); print(v)' "${key}" 2>/dev/null
}

trial_meets_sla() {
  local log_file="$1" ttft_v tpot_v
  [[ -z "${CASE_TTFT_TARGETS}" ]] && return 0
  ttft_v="$(read_metric "${log_file}" "${CASE_TTFT_METRIC}")"
  tpot_v="$(read_metric "${log_file}" "${CASE_TPOT_METRIC}")"
  awk -v v="${ttft_v:-999999}" -v targets="${CASE_TTFT_TARGETS//|/ }" -v tv="${tpot_v:-999999}" \
      -v tt="${CASE_TPOT_TARGET:-999999}" 'BEGIN{
    ok_ttft=0; n=split(targets,a," ");
    for(i=1;i<=n;i++) if(a[i]!="" && v<=a[i]*1000) ok_ttft=1;
    ok_tpot=(tt>=999999 || tv<=tt);
    exit !(ok_ttft && ok_tpot)
  }'
}

calibrate_hit_rate() {
  local log_file actual delta
  (( VLLM_AUTO_CALIBRATE )) || return 0
  (( CASE_NO_SHARED_PREFIX )) && return 0
  log_file="$(trial_log_path inf baseline)"
  actual="$(read_actual_hit_rate "${log_file}")"
  [[ -n "${actual}" ]] || { warn "实测命中率不可用, 跳过校准"; return 0; }
  delta="$(awk -v a="${actual}" -v t="${CASE_THEORY_HIT}" 'BEGIN{printf "%.4f", a-t}')"
  if awk -v d="${delta}" -v tol="${VLLM_HIT_TOLERANCE}" 'BEGIN{if(d<0)d=-d; exit !(d<=tol)}'; then
    log "命中率在容差内: theory=${CASE_THEORY_HIT} actual=${actual} delta=${delta}"
    return 0
  fi
  warn "命中率偏差超标: theory=${CASE_THEORY_HIT} actual=${actual} delta=${delta}"
  return 1
}

finite_rate_candidates() {
  local base="$1"
  if [[ -n "${VLLM_REQUEST_RATES}" ]]; then
    echo "${VLLM_REQUEST_RATES//,/ }"
    return
  fi
  "${PYTHON_BIN}" - "${base}" "${VLLM_RATE_STEP}" <<'PY'
import sys
base = float(sys.argv[1]); step = max(0.1, float(sys.argv[2]))
rates, r = [], base
while r > 0:
    rates.append(round(r, 2)); r -= step
for v in rates:
    print(f"{v:.2f}")
PY
}

refresh_summary() {
  (( dry_run )) && return 0
  [[ -f "${trials_csv}" ]] || return 0
  "${PYTHON_BIN}" "${SUMMARY_PY}" "${trials_csv}" "${summary_tsv}" || true
}

# ---------------- main ----------------
mkdir -p "${log_dir}"
write_run_metadata
detect_block_size

run_case_body() {
  if ! set_case_config "${VLLM_NUM_PROMPTS}"; then
    die "case ${CASE_ID} 参数不可达"
  fi
  log "prefix=${CASE_PREFIX_LEN} context=${CASE_CONTEXT_LEN} N=${CASE_NUM_PROMPTS} theory_hit=${CASE_THEORY_HIT}% conc=${CASE_CONCURRENCY:-unlimited}"

  if (( dry_run )); then
    echo "---- dry-run case ${CASE_ID} ----"
    echo "PREFIX_LEN=${CASE_PREFIX_LEN} CONTEXT_LEN=${CASE_CONTEXT_LEN} TOTAL=$((CASE_PREFIX_LEN+CASE_CONTEXT_LEN))"
    run_trial inf baseline
    return 0
  fi

  # baseline (inf)
  run_trial inf baseline
  refresh_summary

  # 命中率校准
  local calib_iter=0
  while (( calib_iter < VLLM_CALIBRATION_MAX_ITERS )); do
    if calibrate_hit_rate; then break; fi
    calib_iter=$((calib_iter+1))
    (( calib_iter >= VLLM_CALIBRATION_MAX_ITERS )) && break
    # 按实测偏差调整 prefix 长度, 重跑 baseline
    local bf="${log_dir}/${CASE_ID}__p${CASE_NUM_PROMPTS}__rate_inf.metrics_before}"
    local af="${log_dir}/${CASE_ID}__p${CASE_NUM_PROMPTS}__rate_inf.metrics_after}"
    local actual hit_delta new_prefix
    actual="$("${PYTHON_BIN}" "${METRICS_PY}" hit-rate "${bf}" "${af}" | \
      "${PYTHON_BIN}" -c 'import json,sys; print(json.load(sys.stdin).get("hit_rate_pct"))' 2>/dev/null)"
    hit_delta="$(awk -v a="${actual}" -v t="${CASE_HIT_PCT}" -v l="${CASE_INPUT_LEN}" 'BEGIN{printf "%.6f", (t-a)/100.0*l}')"
    new_prefix="$(awk -v p="${CASE_PREFIX_LEN}" -v d="${hit_delta}" -v b="${VLLM_BLOCK_SIZE}" \
      'BEGIN{v=p+d; if(v<0)v=0; printf "%d", int(v/b+0.5)*b}')"
    if (( new_prefix <= 0 || new_prefix >= CASE_INPUT_LEN )); then
      warn "校准后 prefix 越界, 停止校准"; break
    fi
    CASE_PREFIX_LEN="${new_prefix}"
    CASE_CONTEXT_LEN=$((CASE_INPUT_LEN - CASE_PREFIX_LEN))
    CASE_THEORY_HIT="$(awk -v n="${CASE_NUM_PROMPTS}" -v m="${VLLM_COLD_MISSES}" -v p="${CASE_PREFIX_LEN}" -v l="${CASE_INPUT_LEN}" \
      'BEGIN{printf "%.6f", 100.0*(n-m)*p/(n*l)}')"
    log "校准迭代 ${calib_iter}: prefix=${CASE_PREFIX_LEN} context=${CASE_CONTEXT_LEN} theory=${CASE_THEORY_HIT}%"
    # 清 baseline 退出码使其重跑
    rm -f "${log_dir}/${CASE_ID}__p${CASE_NUM_PROMPTS}__rate_inf.exitcode"
    run_trial inf baseline
  done

  # 有限请求率回测
  local base_rps
  base_rps="$(read_metric "${log_dir}/${CASE_ID}__p${CASE_NUM_PROMPTS}__rate_inf.log" request_throughput)"
  [[ -n "${base_rps}" ]] || base_rps=0
  for rate in $(finite_rate_candidates "${base_rps}"); do
    run_trial "${rate}" descending
    refresh_summary
    if (( VLLM_STOP_ON_SLA )); then
      trial_meets_sla "${log_dir}/${CASE_ID}__p${CASE_NUM_PROMPTS}__rate_$(sanitize_slug "${rate}").log" && break
    fi
  done
  return 0
}

for raw in "${CASES[@]}"; do
  parse_case "${raw}"
  log "CASE=${CASE_ID} in=${CASE_INPUT_LEN} out=${CASE_OUTPUT_LEN} hit=${CASE_HIT_PCT}%"

  case_id_base="${CASE_ID}"
  conc_list=()
  if [[ -z "${CASE_CONCURRENCY}" ]]; then
    conc_list=("")
  elif [[ "${CASE_CONCURRENCY}" == *"|"* ]]; then
    IFS='|' read -r -a conc_list <<< "${CASE_CONCURRENCY}"
  else
    conc_list=("${CASE_CONCURRENCY}")
  fi

  for conc in "${conc_list[@]}"; do
    CASE_CONCURRENCY="${conc}"
    if [[ -n "${conc}" && ${#conc_list[@]} -gt 1 ]]; then
      CASE_ID="${case_id_base}_c${conc}"
    else
      CASE_ID="${case_id_base}"
    fi
    run_case_body
  done
  CASE_ID="${case_id_base}"
done

refresh_summary

if (( plot_requested )) && (( ! dry_run )); then
  [[ -f "${SUMMARY_PY}" ]] && "${PYTHON_BIN}" "${PLOT_PY}" "${summary_tsv}" "${out_dir}" "${plot_cell}" 2>/dev/null || true
fi

# 结果直接打到终端, 方便直接复制/贴报告; RESULT_CAT=0 可关闭。
if [[ "${RESULT_CAT:-1}" == "1" && -s "${summary_tsv}" ]]; then
  echo
  echo "==================== ${summary_tsv##*/} ===================="
  cat "${summary_tsv}"
  echo "====================================================="
fi

log "完成: ${out_dir}"
exit "${run_failure}"
