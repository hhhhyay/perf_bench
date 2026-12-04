#!/usr/bin/env bash
# ============================================================
# vLLM 在线抓取 torch profiler (CPU/GPU) + 性能分析 + md/html 报告
# 参考 sglang/prof_capture.sh 的流程, 分析层直接复用:
#   sglang/prof_analyze.py   -> prof_summary.md / prof_kernels.csv / prof_ranks.csv
#                              / prof_sched.csv / prof_gaps_top.csv
#   sglang/prof_dashboard.py -> prof_dashboard.html (端到端对账 + kernel 类目 +
#                              rank 对称 + 空泡诊断 + 调度/通信)
#
# 为什么能复用: vLLM 与 sglang 都用 PyTorch tensorboard_trace_handler,
# trace 均为 *.trace.json.gz (Chrome trace)。已实测 vLLM 0.34.0 的
# rank0 trace 可被 prof_analyze.py 正确解析 (nvjet GEMM / FlashAttn / aten::mm)。
#
# 流程 (capture):
#   0) [--perf-first] 不开 profiler 完整跑一遍同负载, 作为客户端对账基准
#   1) 起后台负载 (vllm bench serve, 与容量脚本同口径: random + random-prefix-len)
#   2) 轮询 /metrics 的 vllm:num_requests_running, 负载稳定后才抓
#   3) POST /start_profile {profile_prefix, delay_iterations, max_iterations}
#   4) 等 trace 落盘 (大小连续两次不变 + gzip -t 校验)
#   5) 按 profile_prefix 收集 rank trace, 过滤 async_llm 的 CPU-only trace
#   6) [--flush-cache] 用不同 profile_prefix 避免多轮混杂
#   7) 对账: --save-result 的 JSON -> driver.jsonl -> prof_dashboard.py 对账面板
#
# 子命令:
#   start-prof-server  起带 --profiler-config 的独立容器 (不碰他人容器)
#   stop-prof-server   删除该容器
#   capture            抓 prof + 生成 md/html
#   analyze            只分析已有 trace 目录 (抓失败/重跑分析时用)
#   help
#
# 用法示例:
#   # 起服务 (独立容器, GPU1, 宿主机端口 18080, trace 落在 /data/prof_traces)
#   bash vllm/vllm_prof_capture.sh start-prof-server --gpu 1 --port 18080 \
#        --trace-dir /data/prof_traces
#   # decode: 4k in / 1024 out / 并发 32 / 抓 10 步, 先跑一遍 perf 基准
#   BASE_URL=http://127.0.0.1:18080 bash vllm/vllm_prof_capture.sh capture \
#        --mode decode --case '4k,1024,0' --bs 32 --perf-first --load-need 16
#   # prefill: 4096 in / out=1 / 90% 命中
#   BASE_URL=http://127.0.0.1:18080 bash vllm/vllm_prof_capture.sh capture \
#        --mode prefill --case '4096,1,90' --num-steps 5
#   # 已有外部负载, 只挂 profiler
#   BASE_URL=http://127.0.0.1:8000 bash vllm/vllm_prof_capture.sh capture \
#        --mode decode --case '8k,256,0' --no-driver --load-need 1
#   # 已有 trace, 重新分析
#   bash vllm/vllm_prof_capture.sh analyze ./all_result/vllm_prof_decode_xxx --mode decode
#
# 关键参数:
#   --mode prefill|decode     必填 (capture/analyze)
#   --case IN,OUT,HIT         IN/OUT 支持 k/K/m/M; HIT=0..100 命中率(%)
#                             HIT>0 时用 --random-prefix-len 反推, block 对齐
#   --bs N                    decode 并发 (--max-concurrency), 默认 32
#   --num-steps N             max_iterations, 默认 prefill 5 / decode 10
#   --start-step N            delay_iterations, 默认 0
#   --activities A,B          CPU,CUDA (vLLM 用 CUDA 不是 GPU), 默认 CPU,CUDA
#   --wait-sec N              负载就绪后再稳定 N 秒, 默认 8
#   --load-need N             num_requests_running 达到 N 且连续 3 次采样, 默认 bs(最小4)
#   --ready-timeout N         等就绪超时秒, 默认 240
#   --num-prompts N           驱动请求数, 默认 512 (长输入 >=32k 时 128)
#   --block-size N            KV cache block size, 默认 16 (命中率反推用;
#                             vLLM 0.34 实测部分环境为 64, 可用 VLLM_BLOCK_SIZE 覆盖)
#   --trace-dir DIR           服务端 trace 落盘目录 (start-prof-server 用)
#   --local-trace-dir DIR     客户端侧同一目录路径 (共享存储映射不同时用)
#   --output-dir DIR          结果目录, 默认 ./all_result/vllm_prof_<mode>_<tag>_<ts>
#   --capture-timeout N       等 trace 落盘超时秒, 默认 1800
#   --expect-ranks N          期望 rank trace 数, 默认 1 (多 TP 请指定)
#   --profile-prefix PREFIX   trace 前缀, 默认 vllmprof_<mode>_<tag>_<ts>
#   --driver-in-container     负载在容器内跑 (start-prof-server 起的容器默认开启)
#   --driver-local            负载在本地跑 (外部服务默认)
#   --perf-first              抓 prof 前先完整跑一遍同负载作为客户端性能基准
#   --flush-cache             每轮前 POST /reset_prefix_cache (vLLM 0.34 该接口可能 404, 尽力而为)
#   --no-analyze              只抓不分析
#   --no-driver               不启动内置负载 (外部已有流量)
#   --keep-load               抓完保留负载
#   --accept FLOAT            decode 的 accept_length (非 spec 场景用 1, 默认 1)
#   --dry-run                 只打印命令
#
# 环境变量:
#   BASE_URL MODEL TOKENIZER PYTHON_BIN CONTAINER IMAGE MODEL_PATH GPU HOST_PORT
#   MAX_MODEL_LEN GPU_MEM_UTIL TRACE_DIR_CONTAINER LOCAL_TRACE_DIR
#   DRIVER_IN_CONTAINER ACCEPT SEED VLLM_BLOCK_SIZE
# ============================================================

set -uo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(dirname "$script_dir")"
ANALYZER="${repo_root}/sglang/prof_analyze.py"
DASHBOARD="${repo_root}/sglang/prof_dashboard.py"
PYTHON_BIN="${PYTHON_BIN:-python3}"

BASE_URL="${BASE_URL:-http://127.0.0.1:18080}"
MODEL="${MODEL:-qwen3-8b}"
TOKENIZER="${TOKENIZER:-/model/Qwen3-8B}"
CONTAINER="${CONTAINER:-vllm_prof_bench}"
IMAGE="${IMAGE:-vllm/vllm-openai:latest}"
MODEL_PATH="${MODEL_PATH:-/model/Qwen3-8B}"
GPU="${GPU:-1}"
HOST_PORT="${HOST_PORT:-18080}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.80}"
TRACE_DIR_CONTAINER="${TRACE_DIR_CONTAINER:-/traces}"
LOCAL_TRACE_DIR="${LOCAL_TRACE_DIR:-}"
DRIVER_IN_CONTAINER="${DRIVER_IN_CONTAINER:-0}"
ACCEPT="${ACCEPT:-1}"
SEED="${SEED:-42}"
VLLM_BLOCK_SIZE="${VLLM_BLOCK_SIZE:-16}"

MODE=""
CASE_RAW=""
BS="32"
NUM_STEPS=""
START_STEP="0"
ACTIVITIES="CPU,CUDA"
WAIT_SEC=""
LOAD_NEED=""
READY_TIMEOUT="240"
NUM_PROMPTS=""
TRACE_DIR=""
OUTPUT_DIR=""
CAPTURE_TIMEOUT="1800"
EXPECT_RANKS="1"
PROFILE_PREFIX=""
TP_SIZE="1"
BLOCK_SIZE="${VLLM_BLOCK_SIZE}"
DRY_RUN=0
ANALYZE=1
KEEP_LOAD=0
NO_DRIVER=0
PERF_FIRST=0
FLUSH_CACHE=0

log()  { echo "[INFO]  $(date '+%F %T') $*"; }
warn() { echo "[WARN]  $(date '+%F %T') $*"; }
die()  { echo "[ERROR] $(date '+%F %T') $*" >&2; exit "${2:-1}"; }

usage() { awk '/^# ={10,}/{c++; next} c==1{sub(/^# ?/,""); print} c>1{exit}' "$0"; exit 0; }

parse_len() {
  local v="${1,,}"
  case "$v" in
    *k) echo $(( ${v%?} * 1024 )) ;;
    *m) echo $(( ${v%?} * 1024 * 1024 )) ;;
    ''|*[!0-9]*) die "非法长度: $1" ;;
    *) echo "$v" ;;
  esac
}

# ---------- 服务端管理 ----------
start_prof_server() {
  TRACE_DIR=""
  TP_SIZE="1"
  while (( $# > 0 )); do
    case "$1" in
      --gpu) GPU="$2"; shift 2 ;;
      --port) HOST_PORT="$2"; BASE_URL="http://127.0.0.1:${HOST_PORT}"; shift 2 ;;
      --trace-dir) TRACE_DIR="$2"; shift 2 ;;
      --model) MODEL_PATH="$2"; shift 2 ;;
      --tp) TP_SIZE="$2"; shift 2 ;;
      --image) IMAGE="$2"; shift 2 ;;
      --container) CONTAINER="$2"; shift 2 ;;
      *) die "start-prof-server 未知参数: $1" ;;
    esac
  done
  [[ -n "${TRACE_DIR}" ]] || die "必须指定 --trace-dir (服务端可写绝对路径)"
  [[ "${TRACE_DIR}" == /* ]] || die "--trace-dir 必须是绝对路径"
  mkdir -p "${TRACE_DIR}"
  if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER}$"; then
    die "容器 ${CONTAINER} 已存在, 请先 stop-prof-server"
  fi

  local profiler_cfg
  profiler_cfg="{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${TRACE_DIR_CONTAINER}\",\"torch_profiler_activities\":[\"CPU\",\"CUDA\"],\"torch_profiler_use_gzip\":true}"
  local -a cmd=(
    docker run -d --name "${CONTAINER}"
    --gpus "\"device=${GPU}\"" --shm-size=16g
    -v "$(dirname "${MODEL_PATH}"):/model:ro"
    -v "${TRACE_DIR}:${TRACE_DIR_CONTAINER}"
    -p "${HOST_PORT}:8000"
    "${IMAGE}" "/model/$(basename "${MODEL_PATH}")"
    --served-model-name "${MODEL}" --port 8000
    --enable-prefix-caching --max-model-len "${MAX_MODEL_LEN}"
    --gpu-memory-utilization "${GPU_MEM_UTIL}"
    --profiler-config "${profiler_cfg}"
  )
  [[ "${TP_SIZE}" -gt 1 ]] && cmd+=(--tensor-parallel-size "${TP_SIZE}")
  printf '[CMD]'; printf ' %q' "${cmd[@]}"; printf '\n'
  "${cmd[@]}" > "${TRACE_DIR}/container_id.txt" 2>&1 || {
    cat "${TRACE_DIR}/container_id.txt"; die "容器启动失败";
  }
  log "等待服务就绪 ..."
  for i in $(seq 1 90); do
    if curl -fsS --max-time 3 "${BASE_URL}/health" >/dev/null 2>&1; then
      log "服务就绪 ($((i*5))s)"; return 0
    fi
    if ! docker ps --format '{{.Names}}' | grep -q "^${CONTAINER}$"; then
      docker logs --tail 30 "${CONTAINER}" 2>&1; die "容器已退出"
    fi
    sleep 5
  done
  docker logs --tail 30 "${CONTAINER}" 2>&1
  die "等待服务就绪超时"
}

stop_prof_server() {
  while (( $# > 0 )); do
    case "$1" in
      --container) CONTAINER="$2"; shift 2 ;;
      *) die "stop-prof-server 未知参数: $1" ;;
    esac
  done
  if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER}$"; then
    docker rm -f "${CONTAINER}" && log "容器 ${CONTAINER} 已删除"
  else
    log "容器 ${CONTAINER} 不存在"
  fi
}

# ---------- 负载探测 ----------
probe_running() {
  local metrics
  metrics="$(curl -s --max-time 5 "${BASE_URL}/metrics" 2>/dev/null)" || return 0
  printf '%s\n' "${metrics}" | awk '
    /^vllm:num_requests_running/ {gsub(/[^0-9.]/,"",$NF); s+=$NF}
    END {printf "%d", s}
  '
}

flush_cache() {
  log "POST ${BASE_URL}/reset_prefix_cache ..."
  local resp
  if resp="$(curl -sS --max-time 20 -X POST "${BASE_URL}/reset_prefix_cache" 2>&1)"; then
    log "reset_prefix_cache -> ${resp:-OK}"
  else
    warn "reset_prefix_cache 失败 (vLLM OpenAI 服务可能返回 404): ${resp}; 用不同 profile_prefix 隔离, 继续"
  fi
}

# 计算命中率反推参数:
#   命中率 = (N-1)/N * (P//B) / ((P+C)//B), P+C=IN_LEN
#   反推 P ≈ H * N/(N-1) * IN_LEN, 向上取 block 对齐
calc_prefix_len() {
  local hit="$1" in_len="$2" n="$3" b="$4"
  "${PYTHON_BIN}" - "${hit}" "${in_len}" "${n}" "${b}" <<'PY'
import sys
hit, in_len, n, b = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
if hit <= 0 or n <= 1:
    print(0); raise SystemExit
cap = (n - 1) / n
if hit / 100.0 >= cap:
    p = in_len  # 顶到上限: 全 prefix 无 context
else:
    p = hit / 100.0 * n / (n - 1) * in_len
p = min(int(round(p / b) * b), in_len)
# 保证 context 至少 1 个 block
if p > in_len - b:
    p = in_len - b
p = max(p, 0)
print(p)
PY
}

# 构造 driver 命令 (global array DRIVER_CMD)
build_driver_cmd() {
  local in_len="$1" out_len="$2" hit="$3" result_dir="$4"
  DRIVER_CMD=(
    vllm bench serve --backend openai --base-url "${BASE_URL}"
    --model "${MODEL}" --tokenizer "${TOKENIZER}"
    --dataset-name random
    --random-input-len "${in_len}" --random-output-len "${out_len}"
    --random-range-ratio 0 --num-prompts "${NUM_PROMPTS}"
    --request-rate inf --disable-tqdm --ignore-eos
    --save-result --result-dir "${result_dir}"
  )
  if (( hit > 0 )); then
    local p c
    p="$(calc_prefix_len "${hit}" "${in_len}" "${NUM_PROMPTS}" "${BLOCK_SIZE}")"
    c=$(( in_len - p ))
    DRIVER_CMD+=(--random-prefix-len "${p}" --random-input-len "${c}")
    local theory
    theory="$("${PYTHON_BIN}" - "${p}" "${c}" "${NUM_PROMPTS}" "${BLOCK_SIZE}" <<'PY'
import sys
p, c, n, b = map(int, sys.argv[1:5])
ph, ch = p // b, (p + c) // b
print(f"{(n-1)/n * ph/ch*100:.2f}" if ch else "0.00")
PY
)"
    log "命中率反推: HIT=${hit}% P=${p} C=${c} N=${NUM_PROMPTS} B=${BLOCK_SIZE} 理论≈${theory}%"
  fi
  if [[ "${MODE}" == "decode" ]]; then
    DRIVER_CMD+=(--max-concurrency "${BS}")
  fi
}

# 起负载: docker exec -d (容器内) 或本地后台
start_driver() {
  local script_path="$1" log_path="$2"
  if (( DRIVER_IN_CONTAINER )); then
    docker exec "${CONTAINER}" bash -c "mkdir -p '$(dirname "${script_path}")'"
    docker cp "${script_path}" "${CONTAINER}:${script_path}" >/dev/null
    docker exec "${CONTAINER}" chmod +x "${script_path}"
    docker exec -d "${CONTAINER}" "${script_path}"
  else
    ( exec "${script_path}" ) > "${log_path}" 2>&1 < /dev/null &
  fi
  DRIVER_PID=$!
  log "驱动负载已启动 (driver_in_container=${DRIVER_IN_CONTAINER})"
}

write_driver_script() {
  local path="$1" log_path="$2" result_dir="$3"
  {
    echo '#!/usr/bin/env bash'
    printf 'exec'
    printf ' %q' "${DRIVER_CMD[@]}"
    printf ' > %q 2>&1\n' "${log_path}"
  } > "${path}"
  chmod +x "${path}"
}

stop_driver() {
  if (( KEEP_LOAD )); then log "--keep-load: 保留负载"; return 0; fi
  if (( DRIVER_IN_CONTAINER )); then
    docker exec "${CONTAINER}" bash -c "pkill -f 'vllm bench serve' 2>/dev/null || true" || true
    log "已结束容器内负载"
  elif [[ -n "${DRIVER_PID:-}" ]] && kill -0 "${DRIVER_PID}" 2>/dev/null; then
    kill "${DRIVER_PID}" 2>/dev/null || true
    for _ in 1 2 3 4 5; do kill -0 "${DRIVER_PID}" 2>/dev/null || break; sleep 1; done
    kill -9 "${DRIVER_PID}" 2>/dev/null || true
    log "已结束负载 pid=${DRIVER_PID}"
  fi
}

wait_load_ready() {
  local need="$1" result_dir="${2:-}"
  local deadline=$(( $(date +%s) + READY_TIMEOUT ))
  local cur hits=0
  log "等待负载就绪: num_requests_running >= ${need}"
  while (( $(date +%s) < deadline )); do
    # 短负载 (如 num-prompts 很小) 可能在探测前就跑完; 此时结果 JSON 已生成,
    # 直接返回, 不再空等 (profiler 仍能抓到 trace 落盘前的最后若干 step)。
    if [[ -n "${result_dir}" ]] && \
       (( $(find "${result_dir}" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l) > 0 )); then
      log "driver 已完成并生成结果 JSON, 跳过就绪等待"
      return 0
    fi
    cur="$(probe_running)"
    cur="${cur:-0}"
    if (( cur >= need )); then
      hits=$((hits + 1))
      if (( hits >= 3 )); then log "负载就绪: running=${cur} (连续 ${hits} 次)"; return 0; fi
    else
      hits=0
    fi
    sleep 2
  done
  warn "等待负载就绪超时: 当前 ${cur:-?} / 目标 ${need}; 继续按固定等待 ${WAIT_SEC}s 抓取"
  return 1
}

# 等 trace 大小稳定 + gzip 完整性校验
wait_trace_stable() {
  local dir="$1" prefix="$2" timeout="$3"
  local deadline=$(( $(date +%s) + timeout )) prev="" same=0 ready=0
  local snap cur_cnt
  snap() {
    find "${dir}" -maxdepth 1 -name "${prefix}*rank*.trace.json.gz" -size +0c -printf '%f:%s\n' 2>/dev/null | sort | md5sum
  }
  while (( $(date +%s) < deadline )); do
    cur_cnt=$(find "${dir}" -maxdepth 1 -name "${prefix}*rank*.trace.json.gz" -size +0c 2>/dev/null | wc -l)
    local s; s="$(snap)"
    if [[ "$s" == "$prev" ]]; then
      same=$((same + 1))   # 注意: 不能用 (( same++ )), 当 same=0 时后缀自增返回假会触发重置
    else
      same=0
    fi
    if (( cur_cnt >= EXPECT_RANKS && same >= 2 )); then
      local ok=1 f
      for f in "${dir}"/${prefix}*rank*.trace.json.gz; do
        [[ -e "$f" ]] || continue
        gzip -t "$f" 2>/dev/null || ok=0
      done
      if (( ok )); then ready=1; break; fi
    fi
    prev="$s"; sleep 3
  done
  (( ready )) || warn "trace 可能仍在写入 (${timeout}s 内大小未稳定或 gzip 校验未过), 分析结果可能不完整"
}

# ---------- 分析 (md/html) ----------
run_analyze() {
  local dir="$1" mode="$2" tag="$3" num_steps="$4" bs="$5"
  [[ -f "${ANALYZER}" ]] || die "分析器不存在: ${ANALYZER}"
  # 只分析 rank trace: async_llm 是 CPU-only (0 events), 会污染 rank 表
  local rank_dir="${dir}/rank_traces"
  mkdir -p "${rank_dir}"
  local n=0 f
  for f in "${dir}"/${PROFILE_PREFIX}*rank*.trace.json.gz "${dir}"/*rank*.trace.json.gz; do
    [[ -e "$f" ]] || continue
    cp -f "$f" "${rank_dir}/" 2>/dev/null && (( n++ ))
  done
  if (( n == 0 )); then
    # analyze 子命令: 目录里可能没有 PROFILE_PREFIX, 兜底全找
    for f in "${dir}"/*.trace.json.gz; do
      [[ -e "$f" ]] || continue
      case "$(basename "$f")" in *async_llm*) continue ;; esac
      cp -f "$f" "${rank_dir}/" 2>/dev/null && (( n++ ))
    done
  fi
  (( n > 0 )) || { warn "未找到 rank trace, 跳过分析"; return 1; }
  log "分析 ${n} 个 rank trace -> ${dir}/prof_summary.md"
  "${PYTHON_BIN}" "${ANALYZER}" "${rank_dir}" --out-dir "${dir}" \
    --mode "${mode}" --top 20 || { warn "prof_analyze 失败"; return 1; }

  if [[ -f "${DASHBOARD}" ]]; then
    local -a dcmd=(
      "${PYTHON_BIN}" "${DASHBOARD}" "${dir}" --mode "${mode}"
      --num-steps "${num_steps}" --case "${tag}"
    )
    [[ -n "${bs}" ]] && dcmd+=(--bs "${bs}")
    if [[ "${mode}" == "decode" && -n "${ACCEPT}" ]]; then
      dcmd+=(--accept "${ACCEPT}")
    fi
    "${dcmd[@]}" || warn "prof_dashboard 失败 (md 不受影响)"
  fi
  log "完成: ${dir}/prof_summary.md  ${dir}/prof_dashboard.html"

  # 结果直接打到终端, 方便直接复制/贴报告; RESULT_CAT=0 可关闭。
  if [[ "${RESULT_CAT:-1}" == "1" && -s "${dir}/prof_summary.md" ]]; then
    echo
    echo "==================== prof_summary.md ===================="
    cat "${dir}/prof_summary.md"
    echo "========================================================="
  fi
}

# 把 vLLM result JSON 转成 dashboard 认识的 driver.jsonl
normalize_result() {
  local src="$1" dst="$2" mode="${3:-${MODE}}"
  [[ -f "$src" ]] || { warn "结果文件不存在: $src"; return 1; }
  "${PYTHON_BIN}" - "$src" "$dst" "$mode" "${ACCEPT}" <<'PY'
import json, sys
src, dst, mode, accept = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
try:
    with open(src, encoding="utf-8") as f:
        d = json.load(f)
except Exception as e:
    print(f"[WARN] 解析结果 JSON 失败: {e}")
    raise SystemExit(1)
# vLLM --save-result 输出单行 dict; dashboard 的 read_driver 直接识别 mean_* 字段
keep = ("duration", "num_prompts", "request_throughput", "output_throughput",
        "total_token_throughput", "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms",
        "mean_tpot_ms", "median_tpot_ms", "p99_tpot_ms", "mean_itl_ms", "p99_itl_ms",
        "mean_e2e_latency_ms", "max_concurrency")
out = {k: d[k] for k in keep if k in d}
if not out:
    out = {k: v for k, v in d.items() if not isinstance(v, (list, dict))}
# prof_dashboard 的 decode 对账公式: E2E 隐含 round = Mean TPOT × accept_length。
# vLLM 非 spec 场景每个 engine step 每请求产出 1 token, 故补 accept_length=1
# (spec decode 场景可用 --accept 传入实测值)。
if mode == "decode" and "accept_length" not in out:
    out["accept_length"] = accept
with open(dst, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False)
print("[INFO] driver.jsonl 键: " + ",".join(list(out)[:12]))
PY
}

# ---------- capture 主流程 ----------
capture() {
  while (( $# > 0 )); do
    case "$1" in
      --mode)            MODE="$2"; shift 2 ;;
      --case)            CASE_RAW="$2"; shift 2 ;;
      --bs|--max-concurrency) BS="$2"; shift 2 ;;
      --num-steps)       NUM_STEPS="$2"; shift 2 ;;
      --start-step)      START_STEP="$2"; shift 2 ;;
      --activities)      ACTIVITIES="$2"; shift 2 ;;
      --wait-sec)        WAIT_SEC="$2"; shift 2 ;;
      --load-need)       LOAD_NEED="$2"; shift 2 ;;
      --ready-timeout)   READY_TIMEOUT="$2"; shift 2 ;;
      --num-prompts)     NUM_PROMPTS="$2"; shift 2 ;;
      --block-size)      BLOCK_SIZE="$2"; shift 2 ;;
      --trace-dir)       TRACE_DIR="$2"; shift 2 ;;
      --local-trace-dir) LOCAL_TRACE_DIR="$2"; shift 2 ;;
      --output-dir)      OUTPUT_DIR="$2"; shift 2 ;;
      --capture-timeout) CAPTURE_TIMEOUT="$2"; shift 2 ;;
      --expect-ranks)    EXPECT_RANKS="$2"; shift 2 ;;
      --profile-prefix)  PROFILE_PREFIX="$2"; shift 2 ;;
      --base-url)        BASE_URL="$2"; shift 2 ;;
      --model)           MODEL="$2"; shift 2 ;;
      --tokenizer)       TOKENIZER="$2"; shift 2 ;;
      --container)       CONTAINER="$2"; shift 2 ;;
      --accept)          ACCEPT="$2"; shift 2 ;;
      --driver-in-container) DRIVER_IN_CONTAINER=1; shift ;;
      --driver-local)    DRIVER_IN_CONTAINER=0; shift ;;
      --perf-first)      PERF_FIRST=1; shift ;;
      --flush-cache)     FLUSH_CACHE=1; shift ;;
      --no-analyze)      ANALYZE=0; shift ;;
      --no-driver)       NO_DRIVER=1; shift ;;
      --keep-load)       KEEP_LOAD=1; shift ;;
      --dry-run)         DRY_RUN=1; shift ;;
      *) die "capture 未知参数: $1" ;;
    esac
  done

  [[ "${MODE}" == "prefill" || "${MODE}" == "decode" ]] || die "--mode 必须是 prefill|decode"
  [[ -n "${CASE_RAW}" ]] || { [[ "${MODE}" == "prefill" ]] && CASE_RAW="4096,1,0" || CASE_RAW="4096,1024,0"; }
  [[ -n "${NUM_STEPS}" ]] || { [[ "${MODE}" == "prefill" ]] && NUM_STEPS=5 || NUM_STEPS=10; }
  [[ -n "${WAIT_SEC}" ]] || { [[ "${MODE}" == "prefill" ]] && WAIT_SEC=8 || WAIT_SEC=20; }

  IFS=',' read -r in_s out_s hit_s <<< "${CASE_RAW}"
  hit_s="${hit_s:-0}"
  [[ "${hit_s}" =~ ^[0-9]+$ ]] || die "case 的 HIT 必须是百分数: ${CASE_RAW}"
  (( hit_s >= 0 && hit_s <= 100 )) || die "HIT 须 0..100: ${CASE_RAW}"
  local in_len out_len
  in_len="$(parse_len "${in_s}")"; out_len="$(parse_len "${out_s}")"
  [[ -n "${NUM_PROMPTS}" ]] || { (( in_len >= 32768 )) && NUM_PROMPTS=128 || NUM_PROMPTS=512; }
  [[ -n "${LOAD_NEED}" ]] || { [[ "${MODE}" == "decode" ]] && LOAD_NEED="${BS}" || LOAD_NEED=4; }
  (( LOAD_NEED < 4 )) && LOAD_NEED=4
  local tag="${in_s}o${out_s}h${hit_s}"
  TS="$(date +%Y%m%d_%H%M%S)"
  [[ -n "${PROFILE_PREFIX}" ]] || PROFILE_PREFIX="vllmprof_${MODE}_${tag}_${TS}"
  # profile_prefix 只允许 ascii alnum/._-
  PROFILE_PREFIX="$(printf '%s' "${PROFILE_PREFIX}" | tr -c 'A-Za-z0-9._-' '_')"
  [[ -n "${OUTPUT_DIR}" ]] || OUTPUT_DIR="$(pwd)/all_result/vllm_prof_${MODE}_${tag}_${TS}"
  [[ -n "${LOCAL_TRACE_DIR}" ]] || LOCAL_TRACE_DIR="${TRACE_DIR:-${OUTPUT_DIR}}"
  mkdir -p "${OUTPUT_DIR}"

  build_driver_cmd "${in_len}" "${out_len}" "${hit_s}" "${OUTPUT_DIR}/result"

  log "mode=${MODE} case=${tag} in=${in_len} out=${out_len} bs=${BS} steps=${NUM_STEPS} start=${START_STEP} wait=${WAIT_SEC}s"
  log "base_url=${BASE_URL}  profile_prefix=${PROFILE_PREFIX}"
  log "trace_dir(服务端)=${TRACE_DIR:-未指定}  local_trace_dir(客户端)=${LOCAL_TRACE_DIR}"
  log "output_dir=${OUTPUT_DIR}"

  local payload
  payload="{\"profile_prefix\":\"${PROFILE_PREFIX}\",\"delay_iterations\":${START_STEP},\"max_iterations\":${NUM_STEPS}}"

  if (( DRY_RUN )); then
    log "[dry-run] driver:"; printf '  '; printf '%q ' "${DRIVER_CMD[@]}"; printf '\n'
    log "[dry-run] POST ${BASE_URL}/start_profile -d '${payload}'"
    log "[dry-run] POST ${BASE_URL}/stop_profile"
    log "[dry-run] 分析: ${PYTHON_BIN} ${ANALYZER} ${OUTPUT_DIR}/rank_traces --mode ${MODE} --out-dir ${OUTPUT_DIR}"
    log "[dry-run] 看板: ${PYTHON_BIN} ${DASHBOARD} ${OUTPUT_DIR} --mode ${MODE} --bs ${BS} --case ${tag} --accept ${ACCEPT}"
    exit 0
  fi

  curl -fsS --max-time 5 "${BASE_URL}/health" >/dev/null || die "服务不可达: ${BASE_URL}/health"
  # 确认 profiler 路由已注册 (服务端需带 --profiler-config)
  if ! curl -s --max-time 10 "${BASE_URL}/openapi.json" 2>/dev/null | grep -q '"/start_profile"'; then
    die "服务端未注册 /start_profile: 请用 start-prof-server 起服务, 或给现有服务加 --profiler-config"
  fi

  # ---- 0. perf-first 基准轮 (无 profiler, 客户端指标) ----
  if (( PERF_FIRST )) && (( ! NO_DRIVER )); then
    local perf_dir="${OUTPUT_DIR}/perf_pass"
    mkdir -p "${perf_dir}"
    build_driver_cmd "${in_len}" "${out_len}" "${hit_s}" "${perf_dir}/result"
    (( FLUSH_CACHE )) && flush_cache
    log "[perf基准] 完整跑一遍同负载 (num_prompts=${NUM_PROMPTS})"
    write_driver_script "${perf_dir}/run_driver.sh" "${perf_dir}/driver.log" "${perf_dir}/result"
    start_driver "${perf_dir}/run_driver.sh" "${perf_dir}/driver.log"
    # 等 perf 轮完成
    for i in $(seq 1 400); do
      (( DRIVER_IN_CONTAINER )) || kill -0 "${DRIVER_PID}" 2>/dev/null || break
      (( DRIVER_IN_CONTAINER )) && [[ -n "$(docker exec "${CONTAINER}" bash -c "find '${perf_dir}/result' -name '*.json' 2>/dev/null | head -1" 2>/dev/null)" ]] && break
      sleep 3
    done
    local rj
    if (( DRIVER_IN_CONTAINER )); then
      rj=$(docker exec "${CONTAINER}" bash -c "find '${perf_dir}/result' -name '*.json' 2>/dev/null | head -1" 2>/dev/null)
      [[ -n "$rj" ]] && docker cp "${CONTAINER}:${rj}" "${perf_dir}/result.json" >/dev/null
      rj="${perf_dir}/result.json"
    else
      rj=$(find "${perf_dir}/result" -name '*.json' 2>/dev/null | head -1)
    fi
    [[ -f "$rj" ]] && normalize_result "$rj" "${perf_dir}/driver.jsonl" \
      || warn "[perf基准] 未找到结果 JSON, 对账面板将缺基准数据"
    log "[perf基准] 完成"
    # 恢复 capture 轮的结果目录
    build_driver_cmd "${in_len}" "${out_len}" "${hit_s}" "${OUTPUT_DIR}/result"
  fi

  # ---- 1. 起负载 ----
  if (( ! NO_DRIVER )); then
    (( FLUSH_CACHE )) && flush_cache
    write_driver_script "${OUTPUT_DIR}/run_driver.sh" "${OUTPUT_DIR}/driver.log" "${OUTPUT_DIR}/result"
    start_driver "${OUTPUT_DIR}/run_driver.sh" "${OUTPUT_DIR}/driver.log"
    wait_load_ready "${LOAD_NEED}" "${OUTPUT_DIR}/result" || true
  else
    log "--no-driver: 等待外部流量"
    wait_load_ready 1 || true
  fi
  log "再等 ${WAIT_SEC}s 让负载进入稳定态 ..."
  sleep "${WAIT_SEC}"

  # ---- 2. start_profile ----
  # 先复位: vLLM 若仍在上一轮 profiling 中, start_profile 会阻塞直到超时。
  # stop_profile 幂等, 重复调用安全; 复位后 trace 会先落盘到旧目录, 不影响本轮 prefix。
  curl -sS --max-time 20 -X POST "${BASE_URL}/stop_profile" >/dev/null 2>&1 || true
  log "POST ${BASE_URL}/start_profile -d '${payload}'"
  local resp
  resp="$(curl -sS --max-time 60 -X POST "${BASE_URL}/start_profile" \
    -H 'Content-Type: application/json' -d "${payload}" -w '\nHTTP:%{http_code}' 2>&1)" \
    || die "start_profile 请求失败: ${resp}"
  printf '%s\n' "${resp}" > "${OUTPUT_DIR}/start_profile_resp.txt"
  log "start_profile -> ${resp}"
  [[ "${resp}" == *HTTP:200* ]] || warn "start_profile 非 200, trace 可能不生成"

  # ---- 3. 等 trace 落盘 ----
  # 注意 vLLM 的 max_iterations 到点会自动 stop 并落盘; 若没到点, 下面主动 stop
  local deadline=$(( $(date +%s) + CAPTURE_TIMEOUT )) cnt=0
  while (( $(date +%s) < deadline )); do
    cnt=$(find "${LOCAL_TRACE_DIR}" -maxdepth 1 -name "${PROFILE_PREFIX}*rank*.trace.json.gz" -size +0c 2>/dev/null | wc -l)
    (( cnt >= EXPECT_RANKS )) && break
    sleep 5
  done
  if (( cnt < EXPECT_RANKS )); then
    log "trace 不足 (${cnt}/${EXPECT_RANKS}), POST /stop_profile 强制落盘"
    curl -sS --max-time 30 -X POST "${BASE_URL}/stop_profile" >/dev/null 2>&1 || true
    for _ in $(seq 1 20); do
      sleep 3
      cnt=$(find "${LOCAL_TRACE_DIR}" -maxdepth 1 -name "${PROFILE_PREFIX}*rank*.trace.json.gz" -size +0c 2>/dev/null | wc -l)
      (( cnt >= EXPECT_RANKS )) && break
    done
  fi
  wait_trace_stable "${LOCAL_TRACE_DIR}" "${PROFILE_PREFIX}" 180

  # ---- 4. 收尾 ----
  curl -sS --max-time 30 -X POST "${BASE_URL}/stop_profile" >/dev/null 2>&1 || true
  stop_driver
  trap - EXIT 2>/dev/null || true

  cnt=$(find "${LOCAL_TRACE_DIR}" -maxdepth 1 -name "${PROFILE_PREFIX}*rank*.trace.json.gz" -size +0c 2>/dev/null | wc -l)
  (( cnt > 0 )) || die "未生成 rank trace: 确认 --profiler-config 已启用且 ${LOCAL_TRACE_DIR} 可写"
  log "rank trace 数: ${cnt}"
  find "${LOCAL_TRACE_DIR}" -maxdepth 1 -name "${PROFILE_PREFIX}*" -printf '  %f  %s bytes\n' 2>/dev/null | head -20

  # 拷贝 trace + benchmark 结果到输出目录
  find "${LOCAL_TRACE_DIR}" -maxdepth 1 -name "${PROFILE_PREFIX}*" -exec cp -f {} "${OUTPUT_DIR}/" \; 2>/dev/null || true
  if (( ! NO_DRIVER )); then
    local rj
    rj=$(find "${OUTPUT_DIR}/result" -name '*.json' 2>/dev/null | head -1)
    [[ -f "$rj" ]] && normalize_result "$rj" "${OUTPUT_DIR}/driver.jsonl" \
      || warn "未找到 benchmark 结果 JSON, 对账面板将缺抓取轮数据"
  fi
  curl -s --max-time 5 "${BASE_URL}/server_info" > "${OUTPUT_DIR}/server_info.json" 2>/dev/null || true

  # ---- 5. 分析 ----
  if (( ANALYZE )); then
    run_analyze "${OUTPUT_DIR}" "${MODE}" "${tag}" "${NUM_STEPS}" "${BS}" || warn "分析未完成"
  else
    log "--no-analyze: trace 已保存到 ${OUTPUT_DIR}"
  fi
  log "完成: ${OUTPUT_DIR}"
}

# ---------- analyze 子命令 ----------
analyze_only() {
  local dir="" mode="" bs="" steps="" tag=""
  while (( $# > 0 )); do
    case "$1" in
      --mode) MODE="$2"; shift 2 ;;
      --bs) bs="$2"; shift 2 ;;
      --num-steps) steps="$2"; shift 2 ;;
      --case) tag="$2"; shift 2 ;;
      -h|--help) usage ;;
      *) [[ -z "$dir" ]] && dir="$1" || die "analyze 未知参数: $1"; shift ;;
    esac
  done
  [[ -n "$dir" && -d "$dir" ]] || die "analyze 需要 trace 目录"
  [[ "${MODE}" == "prefill" || "${MODE}" == "decode" ]] || die "analyze 需要 --mode prefill|decode"
  OUTPUT_DIR="$dir"
  PROFILE_PREFIX="__analyze_all__"
  run_analyze "${dir}" "${MODE}" "${tag:-$(basename "$dir")}" "${steps:-10}" "${bs:-32}"
}

# ---------- dispatch ----------
sub="${1:-}"
[[ -n "${sub}" ]] || usage
case "${sub}" in
  start-prof-server) shift; start_prof_server "$@" ;;
  stop-prof-server)  shift; stop_prof_server "$@" ;;
  capture)           shift; capture "$@" ;;
  analyze)           shift; analyze_only "$@" ;;
  -h|--help|help)    usage ;;
  *) die "未知子命令: ${sub}" ;;
esac
