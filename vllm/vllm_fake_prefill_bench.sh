#!/usr/bin/env bash
# ============================================================
# vLLM Fake-Prefill 性能测试 (官方 DecodeBenchConnector)
#
# 服务端用官方 KV connector `DecodeBenchConnector` 跳过真实 prefill:
#   --kv-transfer-config '{"kv_connector":"DecodeBenchConnector",
#     "kv_role":"kv_both","kv_connector_extra_config":{"fill_mean":0.0,"fill_std":0.0}}'
# 客户端用官方 `vllm bench serve` 的 random 数据集, 支持 output>1。
# 指标提取复用 vllm_prefix_metrics.py, 可与普通服务做对照。
#
# 用法:
#   # 1) 启动 fake-prefill 服务 (用自己的容器/端口, 不碰他人进程)
#   bash vllm/vllm_fake_prefill_bench.sh start-server --gpu 1 --port 18080
#   # 2) 跑 benchmark: IN,OUT 为 case, 与 prefix 脚本同格式
#   bash vllm/vllm_fake_prefill_bench.sh bench --case '8k,32' --case '8k,1024'
#   # 3) 普通服务对照
#   bash vllm/vllm_fake_prefill_bench.sh start-server --gpu 1 --port 18080 --normal
#   bash vllm/vllm_fake_prefill_bench.sh bench --case '8k,32' --tag normal
#   # 4) 清理自己的容器
#   bash vllm/vllm_fake_prefill_bench.sh stop-server
# ============================================================

set -uo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
METRICS_PY="${script_dir}/vllm_prefix_metrics.py"

IMAGE="${IMAGE:-vllm/vllm-openai:latest}"
MODEL_PATH="${MODEL_PATH:-/model/Qwen3-8B}"
SERVED_MODEL="${SERVED_MODEL:-qwen3-8b}"
CONTAINER="${CONTAINER:-vllm_fakepf_bench}"
HOST_PORT="${HOST_PORT:-18080}"
GPU="${GPU:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.80}"
FILL_MEAN="${FILL_MEAN:-0.0}"
FILL_STD="${FILL_STD:-0.0}"
BASE_URL="${BASE_URL:-http://127.0.0.1:${HOST_PORT}}"
TOKENIZER="${TOKENIZER:-${MODEL_PATH}}"
TOKEN_UNIT="${TOKEN_UNIT:-1024}"
NUM_PROMPTS="${NUM_PROMPTS:-64}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"
IGNORE_EOS="${IGNORE_EOS:-1}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="./all_result/bench_vllm_fake_prefill_${RUN_ID}"

log()  { echo "[INFO]  $(date '+%F %T') $*"; }
warn() { echo "[WARN]  $(date '+%F %T') $*"; }
die()  { echo "[ERROR] $(date '+%F %T') $*" >&2; exit "${2:-1}"; }

usage() { awk '/^# ={10,}/{c++; next} c==1{sub(/^# ?/,""); print} c>1{exit}' "$0"; exit 0; }

tokens_from_k() {
  local v="${1,,}"
  case "$v" in
    *k) echo $(( ${v%?} * TOKEN_UNIT )) ;;
    *m) echo $(( ${v%?} * TOKEN_UNIT * TOKEN_UNIT )) ;;
    ''|*[!0-9]*) die "非法长度: $1" ;;
    *) echo "$v" ;;
  esac
}

check_gpu_and_port() {
  command -v nvidia-smi >/dev/null 2>&1 || { warn "本机无 nvidia-smi, 跳过显存检查 (在 GPU 节点执行)"; return 0; }
  log "GPU ${GPU} 状态:"
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader | sed -n "$((GPU+1))p"
  if command -v ss >/dev/null 2>&1; then
    if ss -ltnp 2>/dev/null | grep -q ":${HOST_PORT} "; then
      die "端口 ${HOST_PORT} 已被占用, 请换端口 (HOST_PORT=...)"
    fi
  fi
}

start_server() {
  local normal=0
  while (( $# > 0 )); do
    case "$1" in
      --gpu) GPU="$2"; shift 2 ;;
      --port) HOST_PORT="$2"; BASE_URL="http://127.0.0.1:${HOST_PORT}"; shift 2 ;;
      --normal) normal=1; shift ;;
      --image) IMAGE="$2"; shift 2 ;;
      --model) MODEL_PATH="$2"; shift 2 ;;
      *) die "start-server 未知参数: $1" ;;
    esac
  done
  check_gpu_and_port
  if docker ps --format '{{.Names}}' | grep -q "^${CONTAINER}$"; then
    die "容器 ${CONTAINER} 已存在, 请先 stop-server (不会自动删除他人容器)"
  fi

  local kv_args=()
  if (( ! normal )); then
    kv_args=(--kv-transfer-config
      "{\"kv_connector\":\"DecodeBenchConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"fill_mean\":${FILL_MEAN},\"fill_std\":${FILL_STD}}}")
    log "模式: Fake-Prefill (DecodeBenchConnector)"
  else
    log "模式: 普通服务 (对照基线)"
  fi

  local -a cmd=(
    docker run -d --name "${CONTAINER}"
    --gpus "\"device=${GPU}\"" --shm-size=16g
    -v "$(dirname "${MODEL_PATH}"):/model:ro"
    -p "${HOST_PORT}:8000"
    "${IMAGE}" /model/"$(basename "${MODEL_PATH}")"
    --served-model-name "${SERVED_MODEL}" --port 8000
    --enable-prefix-caching --max-model-len "${MAX_MODEL_LEN}"
    --gpu-memory-utilization "${GPU_MEM_UTIL}"
  )
  cmd+=("${kv_args[@]}")

  printf '[CMD]'; printf ' %q' "${cmd[@]}"; printf '\n'
  "${cmd[@]}" > "${OUT_DIR}.container_id" 2>&1 || { cat "${OUT_DIR}.container_id"; die "容器启动失败"; }
  log "容器 ${CONTAINER} 已创建, 等待 /health ..."
  for i in $(seq 1 90); do
    if curl -fsS --max-time 3 "${BASE_URL}/health" >/dev/null 2>&1; then
      log "服务就绪 (等待 $((i*5))s)"; return 0
    fi
    if ! docker ps --format '{{.Names}}' | grep -q "^${CONTAINER}$"; then
      docker logs --tail 30 "${CONTAINER}" 2>&1; die "容器已退出"
    fi
    sleep 5
  done
  docker logs --tail 30 "${CONTAINER}" 2>&1
  die "等待服务就绪超时"
}

stop_server() {
  if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER}$"; then
    docker rm -f "${CONTAINER}" && log "容器 ${CONTAINER} 已删除"
  else
    log "容器 ${CONTAINER} 不存在, 无需清理"
  fi
}

run_bench() {
  local tag="fakepf"
  local -a cases=()
  while (( $# > 0 )); do
    case "$1" in
      --case) cases+=("$2"); shift 2 ;;
      --case=*) cases+=("${1#*=}"); shift ;;
      --tag) tag="$2"; shift 2 ;;
      --base-url) BASE_URL="$2"; shift 2 ;;
      --num-prompts) NUM_PROMPTS="$2"; shift 2 ;;
      --max-concurrency) MAX_CONCURRENCY="$2"; shift 2 ;;
      *) die "bench 未知参数: $1" ;;
    esac
  done
  (( ${#cases[@]} )) || die "bench 至少需要一个 --case IN,OUT"
  mkdir -p "${OUT_DIR}/logs"

  for raw in "${cases[@]}"; do
    IFS=',' read -r in_s out_s <<< "${raw}"
    local in_len out_len
    in_len="$(tokens_from_k "${in_s}")"
    out_len="$(tokens_from_k "${out_s}")"
    local log_file="${OUT_DIR}/logs/${tag}_in${in_s}_out${out_s}.log"
    local before="${log_file}.metrics_before" after="${log_file}.metrics_after"

    log "case in=${in_len} out=${out_len} tag=${tag}"
    curl -fsS --max-time 15 "${BASE_URL}/metrics" > "${before}" 2>/dev/null || true
    vllm bench serve \
      --backend openai --base-url "${BASE_URL}" --model "${SERVED_MODEL}" \
      --tokenizer "${TOKENIZER}" \
      --dataset-name random --random-input-len "${in_len}" --random-output-len "${out_len}" \
      --random-range-ratio 0 \
      --num-prompts "${NUM_PROMPTS}" --request-rate inf \
      --max-concurrency "${MAX_CONCURRENCY}" \
      --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 95,99 \
      --ignore-eos --disable-tqdm 2>&1 | tee -a "${log_file}"
    local rc="${PIPESTATUS[0]}"
    curl -fsS --max-time 15 "${BASE_URL}/metrics" > "${after}" 2>/dev/null || true

    local metrics_json hit_json
    metrics_json="$("${PYTHON_BIN}" "${METRICS_PY}" parse-log "${log_file}")"
    hit_json="$("${PYTHON_BIN}" "${METRICS_PY}" hit-rate "${before}" "${after}")"
    echo "METRICS_JSON=${metrics_json}" | tee -a "${log_file}.summary"
    echo "HIT_JSON=${hit_json}" | tee -a "${log_file}.summary"
    echo "EXIT_CODE=${rc}" | tee -a "${log_file}.summary"
    echo "---- ${log_file} ----"
    grep -E "Successful requests|Benchmark duration|Request throughput|Mean TTFT|Mean TPOT|Mean E2EL" "${log_file}"
  done
  # 结果直接打到终端, 方便直接复制/贴报告; RESULT_CAT=0 可关闭。
  if [[ "${RESULT_CAT:-1}" == "1" ]]; then
    local f
    for f in "${OUT_DIR}"/*.summary; do
      [[ -s "$f" ]] || continue
      echo
      echo "==================== ${f##*/} ===================="
      cat "$f"
      echo "====================================================="
    done
  fi
  log "完成: ${OUT_DIR}"
}

mode="${1:-}"
[[ -n "${mode}" ]] || usage
shift
case "${mode}" in
  start-server) start_server "$@" ;;
  stop-server)  stop_server "$@" ;;
  bench)        run_bench "$@" ;;
  -h|--help|help) usage ;;
  *) die "未知模式: ${mode}" ;;
esac
