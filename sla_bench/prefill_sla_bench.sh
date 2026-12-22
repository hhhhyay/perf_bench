#!/usr/bin/env bash
# ============================================================
# prefill_sla_bench.sh v6.9 — 可变命中率 prefix 数据集 + 三流程性能测试
# 每条 trial 统一落 27 列标准指标 (Model/InOut/parallel_config/命中率/np/并发/
# server 峰值/rate/duration/rps/吞吐×3/TTFT·TPOT·ITL mean|p95|p99/E2E)。
# v6.9: prefill 显式传 --np-mult M 时按并发扫描, 每档请求数 = 并发 × M
# v6.8: 三流程清晰分流 + 单文件汇总 all_metrics.tsv (prefill 组在最前, 每组每档都记)
# ============================================================
# 数据集: sla_bench/prefix_hit.py (PREFIX_HIT 参数化, input/output len 任意)
#
# 三流程 (脚本按 OUTPUT、--np-mult 与 --max-concurrency 判定):
#  ① prefill 单测 (OUTPUT=1) — 默认按请求数扫描, 不限并发
#     显式传 --np-mult M 时每档 C 限并发 C、发送 C×M 个请求, 降率回测沿用最佳档并发。
#     rate=inf 扫描求最高吞吐; 传了 SLA 参数时再以 inf_rps 为基准按
#     --rate-step(0.1) 降率回测, 求出满足 SLA 的最大 rps; 不传则只出峰值。
#  ② decode 限并发 (OUTPUT>1 且 --max-concurrency 传有限值)
#     max_concurrency = bs, num_prompts = bs × --np-mult(默认 3),
#     按 --np-list 逐档测试 (每档以其并发数下压), 默认不做 SLA 约束;
#     早停接口保留: --sla-stop-ms > 0 时某档 SLA 超标即停止升压。
#  ③ decode PD 模式 (OUTPUT>1 且 --max-concurrency 未传/inf)
#     忽略 --np-mult, 只用 --request-rate 限流, 按请求率回测。
#
# 回测规则 (默认关闭, 需显式传 SLA 参数):
#   默认只做阶段0 np 饱和扫描, 输出峰值吞吐; 只有传了 --sla-targets /
#   --sla-metric / --sla-stop-ms / --sla 才继续阶段1 的 SLA 回测。
#   阶段0 np 饱和扫描: rate=inf 下请求池从 --np-start 起按 --np-step 倍增,
#     实测 rps 增益 >= --sat-gain% 才继续上打, 不足即止;
#     best_np = 扫描中 rps 最大档; 给 --np-list 则跑固定列表(无自动止)。
#   阶段1 SLA 回测: 以 best_np 的 inf 实测 rps (最高吞吐) 为起点, 先按该请求率实跑
#     一档, 再以 --rate-step (默认 0.1) 递减; 每个请求率只跑一次, 同一次结果同时
#     判定所有 SLA 档 (TTFT 单调下降), 首个满足点 → descend_lock;
#     回测并发口径: 默认各档 num_prompts 固定 = best_np (并发一致, 只有请求率变);
#     --backtest-pool-sec N>0 时改为 pool = max(best_np, rate × N), 压满 N 秒稳态,
#     但各档并发不同 (跨机器对比口径不统一);
#     inf 档已满足 → inf_lock; 降到 0.1 仍不满足 → not_found。
#
# 用法 (perf_bench 仓库根目录, 客户端容器内):
#   BASE_URL=http://192.168.0.65:30000 MODEL=/mnt/gbj/models/xxx \
#   bash sla_bench/prefill_sla_bench.sh \
#        --case '16k,1,80' --case '16k,512,80' \
#        --np-list '4,8,16,32' --max-concurrency 32 --sla-targets '2|3|4'
# 示例: prefill 并发 8/16/32/64/128, 请求数 32/64/128/256/512
#   bash sla_bench/prefill_sla_bench.sh --case '64k,1,90' --np-list '8,16,32,64,128' --np-mult 4
# case 语法: INPUT,OUTPUT,HIT   INPUT 任意(k/K 后缀), OUTPUT 任意, HIT 0-100(0=冷)
# 参数: --np-start N      inf 饱和扫描起始请求数 (默认 64)
#       --np-step F       扫描倍增因子 (默认 2, 即 64→128→256...)
#       --sat-gain P      继续上打的 rps 增益门槛% (默认 3, 不足即停)
#       --np-max N        扫描请求数上限 (默认 1024)
#       --np-list L,N,... 固定扫描列表, 给定则忽略 start/step 自动止
#       --np-mult M       正整数。prefill 显式传入或 decode 限并发时, 请求数=并发×M
#                          此时 np-list/start/max、单点均表示并发。decode 限并发默认 3, PD 忽略
#       --num-prompts N   固定单点 (等价 --np-list N, 跳过扫描)
#       --sla-metric M     SLA 指标, ttft/tpot/itl × mean/p95/p99 共 9 种
#                          (默认 mean_ttft_ms; 传该参数即启用 SLA 回测)
#       --sla-targets S|.. 秒阈值列表 (默认 2|3|4; 传该参数即启用 SLA 回测)
#       --sla-stop-ms N    decode 限并发升压早停阈值 ms (默认 0=不做 SLA 约束;
#                          传该参数即启用 SLA 回测)
#       --sla              显式启用 SLA 回测 (使用上面的默认档位/指标)
#       --no-sla           显式关闭 SLA 回测 (仅跑 np 饱和扫描, 默认行为)
#       --rate-step F      固定降率步长 (默认 0.1, 仅 prefill/PD 回测)
#       --backtest-pool-sec N  回测请求池秒数, pool=max(best_np, rate×N)
#                          (默认 0=固定并发: 各档 num_prompts 都等于 best_np,
#                           跨档/跨机器并发口径一致, 只有请求率在变;
#                           N>0 则按 rate×N 放大池子压满 N 秒, 各档并发不同)
#       --max-concurrency N|inf  最大并发 (默认 inf)。传有限值且 OUTPUT>1 即启用
#                          decode 限并发阶梯 (max_concurrency=bs, 请求数=bs×倍数);
#                          prefill (OUTPUT=1) 会忽略该参数
#       --health-retries N 启动前 /health 探测次数 (默认 6, 每次超时 5s)
#       --health-interval N 重试间隔秒 (默认 5, 即最多等 30s 等服务就绪)
#       --max-trials N     单 SLA 档 trial 上限 (默认 24, 仅回测)
#       --verbose          每条 trial 实时打印客户端 bench 结果 (默认已开启, 保留兼容)
#       --quiet            关闭终端实时输出, 只写 logs/
#       --run-id ID --dry-run
#       run-id 默认取时间戳; 显式指定时目录名会自动再追加时间戳, 避免重复运行混写
# 环境变量: BASE_URL MODEL PYTHON_BIN SEED GROUP(默认取服务端 served_model_name/model_path 末段)
# 输出: ./all_result/sla_${RUN_ID}/
#       all_metrics.tsv   ← 单次任务全量汇总 (Model 在最前, 之后 Mode/Stage + 其余 26 列
#                           + gain + SLA 3 列; 空值统一用 "-" 占位)
#       np_scan.tsv / bs_scan.tsv / sla_backtest.tsv   ← 分表视图
#       logs/
# ============================================================

set -uo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BASE_URL="${BASE_URL:-http://127.0.0.1:30000}"
MODEL="${MODEL:-}"
SEED="${SEED:-42}"
# 显式传 run-id (环境变量或 --run-id) 时, 目录名会再追加时间戳, 避免重复任务混写
RUN_ID_EXPLICIT=0
[[ -n "${RUN_ID:-}" ]] && RUN_ID_EXPLICIT=1
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
DRY_RUN=0
# VERBOSE=1 / --verbose: 把每条 trial 的客户端 bench 输出同时打到终端 (仍写日志), 默认开启;
# VERBOSE=0 或 --quiet: 只写日志
VERBOSE="${VERBOSE:-1}"
# 兼容容器内 sglang 源码未安装到 site-packages 的场景:
# 显式设置 PYTHONPATH 后, 所有 "$PYTHON_BIN" 调用自动继承
export PYTHONPATH="${PYTHONPATH:-}${PYTHONPATH:+:}${SGLANG_PYTHONPATH:-/sgl-workspace/sglang/python}"

SLA_METRIC="mean_ttft_ms"
SLA_TARGETS="2|3|4"     # 默认 SLA 档位: mean TTFT 2|3|4 s
SLA_STOP_MS=""          # decode 阶梯早停阈值 ms; 空/0=不早停 (默认不做 SLA 约束)
# SLA 回测开关: 默认 0 = 只跑 np 饱和扫描, 不做降率回测。
# 显式传 --sla-targets / --sla-metric / --sla-stop-ms / --sla 才置 1。
SLA_ENABLE="${SLA_ENABLE:-0}"
# 回测请求池: 0 = 固定并发 (各档 num_prompts 均 = best_np, 跨档/跨机器口径一致,
#   只有请求率在变); N > 0 = pool = max(best_np, rate × N), 按请求率×时长放大池子
#   压满 N 秒, 稳态压力更足但各档并发不同 (跨机器对比时口径不统一)。
BACKTEST_POOL_SEC="${BACKTEST_POOL_SEC:-0}"
HEALTH_RETRIES="${HEALTH_RETRIES:-6}"    # 启动前 /health 探测次数 (server 刚起时可能未就绪)
HEALTH_INTERVAL="${HEALTH_INTERVAL:-5}"  # 每次重试间隔秒
NUM_PROMPTS="${NUM_PROMPTS:-64}"
NP_START="${NP_START:-64}"
NP_STEP="2"
SAT_GAIN="3"
NP_MAX="1024"
NP_LIST=""
RATE_STEP="0.1"
MAX_TRIALS=24
MAX_CONC="inf"          # inf = 不传 --max-concurrency
NP_MULT=""              # 空=自动 (decode 限并发→3, 其余→1); 传值强制覆盖
mc_args=()
[[ "$MAX_CONC" != "inf" ]] && mc_args=(--max-concurrency "$MAX_CONC")

# ---- 27 列元数据来源 ----
# Model 列: 优先级 GROUP 环境变量 > 服务端 /get_server_info 的 served_model_name
# > 客户端 MODEL 末段 > "-"。只看服务端的模型名, 不取 model_path 路径。
GROUP_ENV="${GROUP:-}"
GROUP="${GROUP_ENV:-}"
if [[ -z "$GROUP" && -n "$MODEL" ]]; then
  GROUP="${MODEL%/}"; GROUP="${GROUP##*/}"
fi
GROUP="${GROUP:--}"
PARALLEL_CONFIG="${PARALLEL_CONFIG:-}"   # 空=启动后自动抓 /server_info
PCFG="$PARALLEL_CONFIG"
MC_COL=""                                # 并发两列默认值 (解析后按 MAX_CONC 重建)
MC_ROW=""                                # 并发阶梯逐行覆盖: 该档并发数
PEAK_SAMPLING="${PEAK_SAMPLING:-1}"      # trial 期间采样 server /metrics 峰值
PEAK_INT="${PEAK_INT:-2}"                # 采样间隔 s
PCT_METRICS="${PERCENTILE_METRICS:-ttft,tpot,itl,e2el}"
PCT_VALUES="${METRIC_PERCENTILES:-95,99}"

declare -a CASES=()
declare -a PASSTHROUGH=()

usage() { awk '/^# ={10,}/{c++; next} c==1 || c==2{sub(/^# ?/,""); print} c>2{exit}' "$0"; exit 0; }
log()  { echo "[INFO]  $(date '+%F %T') $*"; }
warn() { echo "[WARN]  $(date '+%F %T') $*"; }
die()  { echo "[ERROR] $(date '+%F %T') $*" >&2; exit "${2:-1}"; }

parse_len() {
  local v="${1,,}"
  case "$v" in
    *k) echo $(( ${v%?} * 1024 )) ;;
    *m) echo $(( ${v%?} * 1024 * 1024 )) ;;
    ''|*[!0-9]*) die "非法长度: $1" ;;
    *) echo "$v" ;;
  esac
}

while (( $# > 0 )); do
  case "$1" in
    --case)         CASES+=("$2"); shift 2 ;;
    --np-start)     NP_START="$2"; shift 2 ;;
    --np-step)      NP_STEP="$2"; shift 2 ;;
    --sat-gain)     SAT_GAIN="$2"; shift 2 ;;
    --np-max)       NP_MAX="$2"; shift 2 ;;
    --np-list)      NP_LIST="$2"; shift 2 ;;
    --num-prompts)  NP_LIST="$2"; shift 2 ;;
    --sla-metric)   SLA_METRIC="$2"; SLA_ENABLE=1; shift 2 ;;
    --sla-targets)  SLA_TARGETS="$2"; SLA_ENABLE=1; shift 2 ;;
    --sla-stop-ms)  SLA_STOP_MS="$2"; SLA_ENABLE=1; shift 2 ;;
    --sla)          SLA_ENABLE=1; shift ;;
    --no-sla)       SLA_ENABLE=0; shift ;;
    --backtest-pool-sec) BACKTEST_POOL_SEC="$2"; shift 2 ;;
    --health-retries)  HEALTH_RETRIES="$2"; shift 2 ;;
    --health-interval) HEALTH_INTERVAL="$2"; shift 2 ;;
    --rate-step)    RATE_STEP="$2"; shift 2 ;;
    --max-concurrency) MAX_CONC="$2"; mc_args=(); [[ "$MAX_CONC" != "inf" ]] && mc_args=(--max-concurrency "$MAX_CONC"); shift 2 ;;
    --np-mult)
      [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || die "--np-mult 必须是正整数"
      NP_MULT="$2"; shift 2 ;;
    --max-trials)   MAX_TRIALS="$2"; shift 2 ;;
    --verbose)      VERBOSE=1; shift ;;
    --quiet)        VERBOSE=0; shift ;;
    --run-id)       RUN_ID="$2"; RUN_ID_EXPLICIT=1; shift 2 ;;
    --dry-run)      DRY_RUN=1; shift ;;
    -h|--help|help) usage ;;
    *)              PASSTHROUGH+=("$1"); shift ;;  # 其余参数透传给 bench CLI
  esac
done

# 并发两列默认值: 依赖 CLI --max-concurrency, 解析后重建
MC_COL="-"; [[ "$MAX_CONC" != "inf" ]] && MC_COL="$MAX_CONC"

# OUT_DIR 必须在参数解析后赋值, 否则 --run-id 不生效
# 用绝对路径, 避免 run_trial() 里 subshell cd 后父 shell 找不到 jsonl
# 显式 run-id 一律再追加时间戳; 未显式传时 RUN_ID 自己就是时间戳
if (( RUN_ID_EXPLICIT )); then
  OUT_DIR="$(pwd)/all_result/sla_${RUN_ID}_$(date +%Y%m%d_%H%M%S)"
else
  OUT_DIR="$(pwd)/all_result/sla_${RUN_ID}"
fi
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "$LOG_DIR"

case "$SLA_METRIC" in
  mean_ttft_ms|p95_ttft_ms|p99_ttft_ms|mean_tpot_ms|p95_tpot_ms|p99_tpot_ms|mean_itl_ms|p95_itl_ms|p99_itl_ms) ;;
  *) die "sla-metric 仅支持 ttft/tpot/itl × mean/p95/p99 (9 种)" ;;
esac

if (( DRY_RUN == 0 )); then
  # 健康检查重试: server 刚启动时端口已监听但 /health 未就绪, 单次探测容易误判
  ready=0
  for (( i = 1; i <= HEALTH_RETRIES; i++ )); do
    if curl -s --max-time 5 -o /dev/null "$BASE_URL/health"; then ready=1; break; fi
    (( i < HEALTH_RETRIES )) && log "[health] ${BASE_URL}/health 未就绪 (${i}/${HEALTH_RETRIES}), ${HEALTH_INTERVAL}s 后重试"
    sleep "$HEALTH_INTERVAL"
  done
  (( ready )) || die "server 不可达: $BASE_URL/health (已重试 ${HEALTH_RETRIES} 次)"
  "$PYTHON_BIN" -c 'from sglang.benchmark.datasets.common import DatasetRow, get_available_tokens' \
    || die "sglang.benchmark.datasets 不可用"
  log "server OK: $BASE_URL"
fi

# parallel_config 27 列自动识别: /server_info 任意层级找 *_size (sglang, 非 1 才拼)
# 服务端信息接口: 新版为 /server_info, 旧版为 /get_server_info (已 deprecated), 依次尝试
fetch_server_info() {
  local u out
  for u in "${BASE_URL%/}/server_info" "${BASE_URL%/}/get_server_info"; do
    out=$(curl -s --max-time 5 "$u" 2>/dev/null || true)
    [[ -n "$out" ]] && { printf '%s' "$out"; return 0; }
  done
  return 0
}

if [[ -z "$PCFG" && "$DRY_RUN" == 0 ]]; then
  info=$(fetch_server_info)
  if [[ -n "$info" ]]; then
    PCFG=$("$PYTHON_BIN" - "$info" <<'PYPCFG'
import json, sys
def dig(d, key):
    if isinstance(d, dict):
        v = d.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return v
        for x in d.values():
            r = dig(x, key)
            if r is not None:
                return r
    return None
def gint(d, key):
    v = dig(d, key)
    return v if isinstance(v, int) and not isinstance(v, bool) else None
def gstr(d, key):
    v = dig(d, key)
    return v if isinstance(v, str) else None
def get_path(d, path):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur
try:
    d = json.loads(sys.argv[1])
except Exception:
    raise SystemExit
parts = []
# TP
tp = gint(d, "tp_size") or 1
parts.append(f"TP{tp}")
# DP (+ DPA 标记)
dp = gint(d, "dp_size") or 1
dp_attn = dig(d, "enable_dp_attention") is True
parts.append(f"DP{dp}" + ("(DPA)" if dp_attn else ""))
# PP (1 省略)
pp = gint(d, "pp_size") or 1
if pp > 1:
    parts.append(f"PP{pp}")
# EP (1 省略)
ep = gint(d, "ep_size") or 1
if ep > 1:
    parts.append(f"EP{ep}")
# ACP (attention cp, 1 省略)
acp = gint(d, "attn_cp_size") or 1
if acp > 1:
    parts.append(f"ACP{acp}")
# KV cache dtype
kv = gstr(d, "kv_cache_dtype") or "auto"
qnt = gstr(d, "quantization")
if qnt:
    parts.append(f"KV{qnt}")
elif kv and kv != "auto":
    parts.append(f"KV{kv}")
# MEM fraction: 原样输出 server_args 里实际传入的值, 不做任何小数位格式化
# (sglang 启动后会按显存/模型自动调整 effective 值, 与 --mem-fraction-static 不一定相等,
#  因此优先取启动参数; 取不到才回退顶层 effective)
def raw_str(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, str):
        return v.strip() or None
    return str(v)
mem_launch = raw_str(get_path(d, ("server_args", "mem_fraction_static")))
mem_eff = raw_str(d.get("mem_fraction_static"))
if mem_eff is None:
    mem_eff = raw_str(dig(d, "mem_fraction_static"))
mem = mem_launch if mem_launch is not None else mem_eff
if mem is not None:
    parts.append("MEM" + mem)
print("-".join(parts))
if mem_launch is not None and mem_eff is not None and mem_launch != mem_eff:
    print(f"[mem] launch={mem_launch} effective={mem_eff}", file=sys.stderr)
PYPCFG
)
  fi
  [[ -n "$PCFG" ]] || PCFG="$PARALLEL_CONFIG"
  [[ -n "$PCFG" ]] && log "[server] parallel_config=$PCFG"
fi

# Model 列以服务端实际部署为准: 客户端 MODEL 可能只是别名/挂载路径 (曾出现标签为
# DeepSeek 但服务端实际是 GLM 的情况)。显式传 GROUP 时不覆盖。
if [[ -z "$GROUP_ENV" && "$DRY_RUN" == 0 ]]; then
  [[ -n "${info:-}" ]] || info=$(fetch_server_info)
  srv_model=$(printf '%s' "${info:-}" | "$PYTHON_BIN" -c 'import json,sys
try: d=json.load(sys.stdin)
except Exception: sys.exit(0)
v=d.get("served_model_name")
if isinstance(v,list): v=v[0] if v else None
v=str(v).strip() if v else ""
v=v.rstrip("/")
print(v.split("/")[-1] if v else "")' 2>/dev/null || true)
  if [[ -n "$srv_model" ]]; then
    [[ "$srv_model" != "$GROUP" ]] && log "[model] 客户端=$GROUP 服务端=$srv_model → TSV 记服务端"
    GROUP="$srv_model"
  fi
fi

# 摘指标: rps metric dur completed actual_hit; completed 不齐视为失败(全 0)
pick_metrics() { # json
  "$PYTHON_BIN" - "$1" "$SLA_METRIC" "$NUM_PROMPTS" <<'PYEOF'
import json, sys
try:
    rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
except Exception:
    print("0 0 0 0 0"); sys.exit(0)
j = rows[-1] if rows else {}
def g(k):
    try: return float(j.get(k))
    except (TypeError, ValueError): return 0.0
hit = 0.0
try: hit = float((j.get("cache_report") or {}).get("cache_hit_rate_pct") or 0)
except Exception: pass
ok = g("completed") == float(sys.argv[3])
if not ok:
    print("0 0 0 0 0"); sys.exit(0)
metric = sys.argv[2] if len(sys.argv) > 2 else "mean_ttft_ms"
print(" ".join(str(round(x, 4)) for x in
    (g("request_throughput"), g(metric), g("duration"), g("completed"), hit)))
PYEOF
}

meet() { "$PYTHON_BIN" -c "import sys; sys.exit(0 if ${1} > 0 and ${1} < ${2} else 1)"; }
fstep() { "$PYTHON_BIN" -c "print(max(round(float('${1}') - float('${2}'), 2), 0.1))"; }
fmul() { "$PYTHON_BIN" -c "import math; print(int(math.floor(float('${1}') * float('${2}'))))"; }

# ---- trial 峰值采样: server /metrics (num_running_reqs / gen_throughput) ----
peak_start() { # $1=输出文件, 返回后台 pid (未启用返回空)
  (( PEAK_SAMPLING == 1 )) || return 0
  ( while :; do
      s=$(curl -s --max-time 2 "${BASE_URL%/}/metrics" 2>/dev/null || true)
      [[ -n "$s" ]] && \
        echo "$(awk '/^sglang:num_running_reqs/{t+=$NF} END{if(t>0)printf "%.0f",t}' <<<"$s") $(awk '/^sglang:gen_throughput/{t+=$NF} END{if(t>0)printf "%.1f",t}' <<<"$s")"
      sleep "$PEAK_INT"
    done ) >> "$1" 2>/dev/null &
  echo $!
}
peak_stop() { [[ -n "${1:-}" ]] && { kill "$1" 2>/dev/null; wait "$1" 2>/dev/null; }; return 0; }

peaks_of() { # $1=json → "peak_gen\tpeak_run", 无采样 → ""
  local f="$1.peaks" r=""
  [[ -s "$f" ]] \
    && r=$(awk '{if($1+0>R)R=$1+0;if($2+0>G)G=$2+0} END{printf "%s\t%s",(G>0?G:""),(R>0?R:"")}' "$f")
  printf '%s' "$r"
}

# ---- 27 列动态字段: bench jsonl 末行 summary ----
# 返回 16 列: [concurrency, peak_output_throughput, peak_concurrency] + 吞吐×3 + ttft/tpot/itl×9 + e2e
# 前 3 列被 row_core 用来填 COLS 第 9-11 位 (core 部分), 后 13 列填 rps 之后 (ex 部分)
pick_extra() { # $1=json
  "$PYTHON_BIN" - "$1" <<'PYXTRA'
import json, sys
rows = []
try:
    rows = [json.loads(s) for s in open(sys.argv[1], encoding="utf-8") if s.strip()]
except Exception:
    pass
j = rows[-1] if rows else {}
d = j.get("duration")
def num(v): return isinstance(v, (int, float)) and not isinstance(v, bool)
def g(*keys):
    for k in keys:
        v = j.get(k)
        if num(v):
            return v
    return ""
# ---- peak 三列 (COLS 第 9-11 位, 放在最前, row_core 拆分使用) ----
conc = g("concurrency")
peak_out = g("max_output_tokens_per_s") or g("peak_output_throughput")
peak_conc = g("max_concurrent_requests") or g("peak_concurrency")
# ---- 吞吐 × 3 ----
ti, to = j.get("total_input_tokens"), j.get("total_output_tokens")
in_tp = g("input_token_throughput") or (round(ti / d, 4) if num(ti) and d else "")
gen_tp = g("output_throughput") or (round(to / d, 4) if num(to) and d else "")
tot_tp = g("total_token_throughput") or \
    (round((ti + to) / d, 4) if num(ti) and num(to) and d else "")
# ---- ttft/tpot/itl × mean/p95/p99 × 9 ----
def met(m, p="mean"):
    v = j.get(f"{p}_{m}_ms")
    return round(v, 4) if num(v) else ""
rest = [in_tp, gen_tp, tot_tp]
for m in ("ttft", "tpot", "itl"):
    rest += [met(m, "mean"), met(m, "p95"), met(m, "p99")]
rest.append(g("mean_e2el_ms", "mean_e2e_latency_ms"))
allv = [conc, peak_out, peak_conc] + rest
# 缺失指标统一用 "-" 占位, 避免 TSV 出现空字段导致列错位
print("\t".join("-" if x == "" else str(x) for x in allv))
PYXTRA
}

# ---- 27 列行组装 (列序见文件头) ----
# pick_extra 返回 16 列: [conc, peak_out, peak_conc | rest×13]
# COLS 前 11 列 = core(14 列, 但 peak 三列来自 pick_extra 前 3 列)
# COLS 后 13 列 = pick_extra 后 13 列
row_core() { # rate np json rps mm dur hit → 打印一行 27 列 (tab)
  local ex_all core ex_part pk_part
  ex_all=$(pick_extra "$3")
  # 拆分: 前 3 列是 peak 信息给 core 用, 后 13 列追加到 rps 后
  pk_part="${ex_all%%$'\t'*}"; tmp="${ex_all#*$'\t'}"
  pk_part2="${tmp%%$'\t'*}"; tmp2="${tmp#*$'\t'}"
  pk_part3="${tmp2%%$'\t'*}"
  ex_part="${tmp2#*$'\t'}"
  core=$(printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s' \
    "${GROUP}" "${IN_LEN}" "${OUT_LEN}" "${PCFG:--}" "${hit_s}" "$7" "$2" \
    "${MC_ROW:-$MC_COL}" \
    "${pk_part}" "${pk_part2}" "${pk_part3}" \
    "$1" "$6" "$4")
  printf '%s\t%s\n' "${core}" "${ex_part}"
}

NP_TSV="${OUT_DIR}/np_scan.tsv"
SCAN_TSV="${OUT_DIR}/bs_scan.tsv"
BACK_TSV="${OUT_DIR}/sla_backtest.tsv"
ALL_TSV="${OUT_DIR}/all_metrics.tsv"   # 单次任务全量汇总: prefill 组在前, 每组每档都记录
COLS="Model,Input_tokens,Generated_tokens,parallel_config,Target_cache_hit(%),Actual_cache_hit(%),num_prompts,max_concurrency,concurrency,peak_output_throughput,peak_concurrency,request_rate,duration_s,rps,input_throughput_tok_s,generate_throughput_tok_s,total_throughput_tok_s,mean_ttft_ms,p95_ttft_ms,p99_ttft_ms,mean_tpot_ms,p95_tpot_ms,p99_tpot_ms,mean_itl_ms,p95_itl_ms,p99_itl_ms,mean_e2e_latency_ms"
COLS_TSV="${COLS//,/$'\t'}"
COLS_TAIL="${COLS_TSV#*$'\t'}"   # 去掉首列 Model, 供 all_metrics 前置 Model 后拼接
printf '%s\t%s\n' "$COLS_TSV" "gain_vs_prev_pct" > "$NP_TSV"
printf '%s\n' "$COLS_TSV" > "$SCAN_TSV"
printf '%s\t%s\t%s\t%s\n' "$COLS_TSV" "sla_metric" "target_s" "lock_type" > "$BACK_TSV"
printf 'Model\tMode\tStage\t%s\tgain_vs_prev_pct\tsla_metric\ttarget_s\tlock_type\n' "$COLS_TAIL" > "$ALL_TSV"

# ---- case 排序: prefill (OUTPUT=1) 全部排在最前, decode 在后 ----
if (( ${#CASES[@]} > 1 )); then
  declare -a _PF=() _DC=()
  for _c in "${CASES[@]}"; do
    IFS=',' read -r _i _o _h <<< "$_c"
    if [[ "$_o" == "1" ]]; then _PF+=("$_c"); else _DC+=("$_c"); fi
  done
  CASES=("${_PF[@]+"${_PF[@]}"}" "${_DC[@]+"${_DC[@]}"}")
  unset _PF _DC _c _i _o _h
fi

for raw_case in "${CASES[@]}"; do
  IFS=',' read -r in_s out_s hit_s <<< "$raw_case"
  [[ "$hit_s" =~ ^[0-9]+$ ]] || die "case 的 HIT 必须是百分数: $raw_case"
  (( hit_s >= 0 && hit_s <= 100 )) || die "hit 须为 0..100: $raw_case"
  IN_LEN=$(parse_len "$in_s")
  OUT_LEN=$(parse_len "$out_s")
  CACHED_LEN=$(( IN_LEN * hit_s / 100 / 64 * 64 ))

  tag="${in_s}o${out_s}h${hit_s}"
  decode_mode=0; (( OUT_LEN > 1 )) && decode_mode=1

  # ---- 模式分流 (三流程) ----
  #  1) prefill 单测 (OUTPUT=1):            显式传 --np-mult 时按并发扫描, 保留请求率回测
  #  2) decode + --max-concurrency 有限值:  max_concurrency=bs, num_prompts=bs×倍数, 按 np_list 扫描, 不回测
  #  3) decode 不传 --max-concurrency (PD): 直接按请求数, 走 prefill 同样的请求率回测
  conc_ladder=0
  if (( decode_mode == 0 )); then
    CUR_MODE="prefill"
    # 仅显式指定倍率时启用并发阶梯。未传时 np 仍表示总请求数。
    if [[ -n "$NP_MULT" ]]; then
      [[ "${NP_LIST:-$NP_START}" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || die "prefill 并发档位必须是正整数"
      conc_ladder=1
      for arg in "${PASSTHROUGH[@]}"; do
        [[ "$arg" != --max-concurrency=* ]] || die "prefill --np-mult 已按档设置并发, 请移除 $arg"
      done
    fi
    if [[ "$MAX_CONC" != "inf" ]]; then
      warn "[prefill] 忽略 --max-concurrency=$MAX_CONC (prefill 并发由 --np-mult 和扫描档位决定)"
    fi
    mc_args=(); MC_COL="-"
  elif [[ "$MAX_CONC" != "inf" ]]; then
    CUR_MODE="decode-conc"
    conc_ladder=1; MC_COL="$MAX_CONC"
  else
    CUR_MODE="decode-pd"
    mc_args=(); MC_COL="-"
  fi
  case_mc="$MAX_CONC"
  if (( ! decode_mode )); then
    case_mc=inf
    (( conc_ladder )) && case_mc=per-step
  fi
  log "== case=$tag L=$IN_LEN O=$OUT_LEN hit=${hit_s}% (cached=$CACHED_LEN) mode=$CUR_MODE max_concurrency=$case_mc"

  run_trial() { # rate json clog
    local rate=$1 json=$2 clog=$3 rc pid
    pid=$(peak_start "$json.peaks")
    # [flush-patch] 每 trial 前清 radix cache, 保证首触碰命中率口径 (防跨 trial 污染)
    curl -s --max-time 10 -X POST "${BASE_URL}/flush_cache" >/dev/null 2>&1 || true
    sleep 2
    local pct_args=()
    # 兼容旧版 prefix_hit.py: 不支持 --percentile-metrics 时不传
    if "$PYTHON_BIN" "$script_dir/prefix_hit.py" --help 2>&1 | grep -q "percentile-metrics"; then
      pct_args=(--percentile-metrics "$PCT_METRICS" --metric-percentiles "$PCT_VALUES")
    fi
    # 注意: 不要用 --extra-request-body 传 sampling_params, 它会整体覆盖 payload 里的
    # sampling_params 并丢掉 max_new_tokens(=output_len), 服务端退回默认 128 token。
    # 采样参数走 bench CLI: 透传 --temperature / --top-p 即可。
    # VERBOSE=1(默认): stdout/stderr 同时 tee 到终端与日志; VERBOSE=0/--quiet: 只落日志
    if [[ "$VERBOSE" == "1" ]]; then
      ( cd "$script_dir/.." && PREFIX_HIT="$hit_s" PREFIX_SEED="$SEED" \
          "$PYTHON_BIN" "$script_dir/prefix_hit.py" \
          --backend sglang --base-url "$BASE_URL" --model "$MODEL" \
          --dataset-name random-ids --tokenize-prompt \
          --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" \
          --random-range-ratio 1.0 --request-rate "$rate" \
          --num-prompts "$NUM_PROMPTS" ${mc_args[@]+"${mc_args[@]}"} \
          --warmup-requests 0 --cache-report --output-details \
          ${pct_args[@]+"${pct_args[@]}"} \
          --output-file "$json" --disable-tqdm \
          ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"} \
      ) > >(tee "$clog") 2>&1
    else
      ( cd "$script_dir/.." && PREFIX_HIT="$hit_s" PREFIX_SEED="$SEED" \
          "$PYTHON_BIN" "$script_dir/prefix_hit.py" \
          --backend sglang --base-url "$BASE_URL" --model "$MODEL" \
          --dataset-name random-ids --tokenize-prompt \
          --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" \
          --random-range-ratio 1.0 --request-rate "$rate" \
          --num-prompts "$NUM_PROMPTS" ${mc_args[@]+"${mc_args[@]}"} \
          --warmup-requests 0 --cache-report --output-details \
          ${pct_args[@]+"${pct_args[@]}"} \
          --output-file "$json" --disable-tqdm \
          ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"} \
      ) > "$clog" 2>&1
    fi
    rc=$?
    peak_stop "$pid"
    return "$rc"
  }
  record() { # rate rps metric dur completed hit [to_all=1]
    local _line _all="${7:-1}"
    _line=$(row_core "$1" "$NUM_PROMPTS" "$json" "$2" "$3" "$4" "$6")
    printf '%s\n' "$_line" >> "$SCAN_TSV"
    # to_all=0 时不写全量汇总 (calib 行只是复用 inf 扫描结果, 避免出现
    # "请求率=实测rps 但性能与 inf 相同" 的误导记录)
    [[ "$_all" == "1" ]] && printf '%s\t%s\t%s\t%s\t-\t-\t-\t-\n' \
      "$GROUP" "$CUR_MODE" "$CUR_STAGE" "${_line#*$'\t'}" >> "$ALL_TSV"
    return 0
  }
  back_row() { # rate np json rps metric dur hit tgt lock
    local _line
    _line=$(row_core "$1" "$2" "$3" "$4" "$5" "$6" "$7")
    printf '%s\t%s\t%s\t%s\n' "$_line" "$SLA_METRIC" "$8" "$9" >> "$BACK_TSV"
    printf '%s\t%s\t%s\t%s\t-\t%s\t%s\t%s\n' \
      "$GROUP" "$CUR_MODE" "backtest" "${_line#*$'\t'}" "$SLA_METRIC" "$8" "$9" >> "$ALL_TSV"
  }

  # ---- 阶段0: np 饱和扫描 (rate=inf, 决定请求池 best_np) ----
  # conc_ladder 已在 case 入口按模式判定:
  #   prefill 显式指定倍率 / decode-conc: 每档 C=bs, num_prompts=C×eff_mult
  #   其余模式: num_prompts=np, 不传 --max-concurrency
  eff_mult=1; (( conc_ladder )) && eff_mult="${NP_MULT:-3}"
  # decode 阶梯 SLA 早停阈值 (ms): 默认 0 = 不早停 (本次默认不做 SLA 约束)
  dec_stop_ms=${SLA_STOP_MS:-0}
  last_ok_np=""; last_ok_rps=""; last_ok_m=""; last_ok_dur=""; last_ok_done=""; last_ok_hit=""
  if [[ -n "$NP_LIST" ]]; then
    IFS=',' read -ra NP_SEQ <<< "$NP_LIST"
    auto_mode=0
  else
    NP_SEQ=(); cur_np="$NP_START"
    while (( cur_np <= NP_MAX )); do NP_SEQ+=("$cur_np"); cur_np=$(fmul "$cur_np" "$NP_STEP"); done
    auto_mode=1
  fi
  log "[np-scan] 档位: ${NP_SEQ[*]} (auto=$auto_mode sat_gain=${SAT_GAIN}% conc_ladder=$conc_ladder mult=$eff_mult mode=$CUR_MODE)"
  best_np=""; best_rps="-1"; best_m=""; best_dur=""; best_done=""; best_hit=""; prev_rps=""
  np_i=0
  for np in "${NP_SEQ[@]}"; do
    if (( conc_ladder )); then
      np_eff=$(fmul "$np" "$eff_mult"); MC_ROW="$np"
      (( decode_mode && np > MAX_CONC )) && warn "[np-scan] 档=$np 超过 --max-concurrency=$MAX_CONC 上限 (仍按 $np 出压)"
      mc_args=(--max-concurrency "$np")   # 每档以其并发数 C 下压
    else
      np_eff="$np"; MC_ROW=""; mc_args=()
    fi
    NUM_PROMPTS="$np_eff"
    json="${LOG_DIR}/${tag}_inf_c${np}.jsonl"; clog="${LOG_DIR}/${tag}_inf_c${np}.log"
    log "[np-scan] 档=$np np=$np_eff rate=inf -> $clog"
    if (( DRY_RUN )); then m="0 0 0 0 0"
    else
      if ! run_trial inf "$json" "$clog"; then warn "[np-scan] 档=$np trial 失败, 见 $clog (跳过)"; continue; fi
      m=$(pick_metrics "$json")
    fi
    read -r rps mm dur done_ hitp <<< "$m"
    gain="-"
    [[ -n "$prev_rps" && "$prev_rps" != "0" ]] \
      && gain=$("$PYTHON_BIN" -c "print(round((float('$rps')-float('$prev_rps'))/float('$prev_rps')*100,2))")
    _npline=$(row_core inf "$np_eff" "$json" "$rps" "$mm" "$dur" "$hitp")
    printf '%s\t%s\n' "$_npline" "$gain" >> "$NP_TSV"
    printf '%s\t%s\t%s\t%s\t%s\t-\t-\t-\n' \
      "$GROUP" "$CUR_MODE" "scan" "${_npline#*$'\t'}" "$gain" >> "$ALL_TSV"
    log "[np-scan] 档=$np np=$np_eff rps=$rps ${SLA_METRIC}=$mm gain=${gain}%"
    if (( DRY_RUN == 0 )) && "$PYTHON_BIN" -c "import sys; sys.exit(0 if float('$rps') > float('$best_rps') else 1)"; then
      best_np=$np_eff; best_rps=$rps; best_m=$mm; best_dur=$dur; best_done=$done_; best_hit=$hitp
    fi
    # decode 模式: 扫描阶段先看 TTFT 早停 (显式 --sla-stop-ms 时启用)
    #   不早停时 dec_stop_ms=0, 只看增益停止; last_ok_* 每档都更新, 最后用 best_np 档作锁定基准
    if (( decode_mode && DRY_RUN == 0 )); then
      if [[ "$dec_stop_ms" != "0" ]] \
        && "$PYTHON_BIN" -c "import sys; sys.exit(0 if float('$mm') > float('$dec_stop_ms') else 1)"; then
        log "[np-scan] 档=$np ${SLA_METRIC}=$mm 超过 SLA ${dec_stop_ms}ms, 停止升压"
        break
      fi
      last_ok_np=$np_eff; last_ok_rps=$rps; last_ok_m=$mm; last_ok_dur=$dur; last_ok_done=$done_; last_ok_hit=$hitp
    fi
    if (( auto_mode && DRY_RUN == 0 && np_i > 0 )); then
      if ! "$PYTHON_BIN" -c "import sys; g='${gain}'; sys.exit(0 if g != '-' and float(g) >= float('${SAT_GAIN}') else 1)"; then
        log "[np-scan] rps 增益 ${gain}% < ${SAT_GAIN}% (边际提升), 停止上打"
        break
      fi
    fi
    prev_rps=$rps; np_i=$((np_i + 1))
  done

  # ---- calib: 复用 best_np 档的 inf 结果 ----
  if [[ -z "$best_np" ]]; then   # dry-run/全失败 → 回退首档
    if (( conc_ladder )); then best_np=$(fmul "${NP_SEQ[0]}" "$eff_mult"); else best_np="${NP_SEQ[0]}"; fi
  fi
  NUM_PROMPTS="$best_np"
  lad="$best_np"; (( conc_ladder )) && lad=$(( best_np / eff_mult ))
  # 回退重跑和 SLA 降率回测均沿用选中档的并发, 与 TSV 记录一致。
  MC_ROW=""; mc_args=()
  if (( conc_ladder )); then
    MC_ROW="$lad"
    mc_args=(--max-concurrency "$lad")
  fi
  json="${LOG_DIR}/${tag}_inf.jsonl"; clog="${LOG_DIR}/${tag}_inf.log"
  if [[ -n "$best_rps" && "$best_rps" != "-1" ]]; then
    inf_rps=$best_rps; inf_m=$best_m; inf_dur=$best_dur; inf_done=$best_done; inf_hit=$best_hit
    [[ -f "${LOG_DIR}/${tag}_inf_c${lad}.jsonl" ]] \
      && cp "${LOG_DIR}/${tag}_inf_c${lad}.jsonl" "$json" 2>/dev/null || true
  elif (( DRY_RUN )); then
    read -r inf_rps inf_m inf_dur inf_done inf_hit <<< "0 0 0 0 0"
  else
    log "[calib] rate=inf np=${NP_SEQ[0]} (扫描全失败, 回退) -> $clog"
    if ! run_trial inf "$json" "$clog"; then
      warn "case $tag inf 标定失败, 见 $clog (跳过该 case)"; continue
    fi
    read -r inf_rps inf_m inf_dur inf_done inf_hit <<< "$(pick_metrics "$json")"
  fi
  # bs_scan rate 列: prefill / decode-pd 显式写 inf_rps (= 回测基准请求率),
  # decode-conc 保持 inf (并发阶梯不做请求率回测)
  INF_JSON="$json"   # 固定 inf 标定的 json, 后续回测循环不得覆盖
  CUR_STAGE="calib"
  # 第 7 参 0 = 不写 all_metrics (该行与 scan 的 best 档完全重复, 只进单点表 bs_scan.tsv)
  calib_rate="$inf_rps"
  (( decode_mode && conc_ladder )) && calib_rate=inf
  record "$calib_rate" "$inf_rps" "$inf_m" "$inf_dur" "$inf_done" "$inf_hit" 0
  log "[calib] best_np=$NUM_PROMPTS rps=$inf_rps ${SLA_METRIC}=$inf_m cache_hit=${inf_hit}%"

  # ---- decode-conc: 并发阶梯扫描锁定 (不做 SLA 降率回测) ----
  # np_list 元素 C = --max-concurrency, num_prompts = C × eff_mult (默认 3)
  # 锁定档直接按 SLA_TARGETS 每档写一行, 早停由 --sla-stop-ms 控制 (默认 0 不早停)
  if (( decode_mode && conc_ladder )); then
    if (( SLA_ENABLE == 0 )); then
      log "[decode] 未指定 SLA 参数, 跳过 SLA 锁定行 (仅保留饱和扫描结果)"
      continue
    fi
    eff_mult="${NP_MULT:-3}"
    if [[ -n "$last_ok_np" ]]; then
      lock_type="decode_sla_lock"
      l_np=$last_ok_np; l_rps=$last_ok_rps; l_m=$last_ok_m; l_hit=$last_ok_hit; l_dur=$last_ok_dur
      log "[decode] 并发锁定: np=$l_np max_conc=$l_np rps=$l_rps ${SLA_METRIC}=$l_m cache_hit=${l_hit}%"
    else
      lock_type="decode_sla_not_found"
      l_np=$NUM_PROMPTS; l_rps=$inf_rps; l_m=$inf_m; l_hit=$inf_hit; l_dur=$inf_dur
      warn "[decode] 无档满足 SLA (最大 rps=$inf_rps, TTFT=$inf_m ms)"
    fi
    MC_ROW=""; (( conc_ladder )) && MC_ROW=$(( l_np / eff_mult ))   # 并发列=bs, 不是请求数
    lf_json="$json"
    lad=$(( l_np / eff_mult ))
    [[ -f "${LOG_DIR}/${tag}_inf_c${lad}.jsonl" ]] && lf_json="${LOG_DIR}/${tag}_inf_c${lad}.jsonl"
    # decode-conc 不做降率回测: 锁定档按满足/不满足各输出一行 (同 rate 的档位合并 target_s)
    IFS='|' read -ra TARGETS <<< "$SLA_TARGETS"
    ok_t=(); bad_t=()
    for tgt_s in "${TARGETS[@]}"; do
      [[ "$tgt_s" =~ ^[0-9.]+$ ]] || continue
      tgt_ms=$("$PYTHON_BIN" -c "print(int(float(${tgt_s})*1000))")
      if [[ "$lock_type" != "decode_sla_not_found" ]] && meet "$l_m" "$tgt_ms"; then
        ok_t+=("$tgt_s")
      else
        bad_t+=("$tgt_s")
      fi
    done
    if (( ${#ok_t[@]} > 0 )); then
      joined=$(printf '%s|' "${ok_t[@]}"); joined="${joined%|}"
      back_row inf "$l_np" "$lf_json" "$l_rps" "$l_m" "$l_dur" "$l_hit" "$joined" "inf_lock"
    fi
    if (( ${#bad_t[@]} > 0 )); then
      joined=$(printf '%s|' "${bad_t[@]}"); joined="${joined%|}"
      back_row inf "$l_np" "$lf_json" "$l_rps" "$l_m" "$l_dur" "$l_hit" "$joined" "not_found"
    fi
    continue
  fi

  # ---- SLA 回测: 单次降率扫描, 一个请求率跑一次同时判定所有 SLA 档 ----
  # 未显式传 SLA 参数时默认不回测, 只保留上面的 np 饱和扫描结果。
  if (( SLA_ENABLE == 0 )); then
    log "[backtest] 未指定 SLA 参数 (--sla-targets/--sla-metric/--sla), 跳过回测"
    continue
  fi
  # 起点 = inf 扫描的最高 rps (实测值), 先按该请求率实跑一档, 再按 --rate-step 递减;
  # 降率过程中 TTFT 单调下降, 因此每档 rate 只需跑一次, 同时为所有未锁定档判定,
  # 天然避免"同一 rate 为不同 SLA 重复跑"的冗余记录。
  IFS='|' read -ra TARGETS <<< "$SLA_TARGETS"
  pending=(); inf_met=()
  for tgt_s in "${TARGETS[@]}"; do
    [[ "$tgt_s" =~ ^[0-9.]+$ ]] || die "非法 SLA 阈值: $tgt_s"
    tgt_ms=$("$PYTHON_BIN" -c "print(int(float(${tgt_s})*1000))")
    if meet "$inf_m" "$tgt_ms"; then inf_met+=("$tgt_s"); else pending+=("$tgt_s"); fi
  done
  # 同一 rate 锁定的多个 SLA 档合并为一行, target_s 用 | 连接, 避免指标列重复
  if (( ${#inf_met[@]} > 0 )); then
    joined=$(printf '%s|' "${inf_met[@]}"); joined="${joined%|}"
    back_row inf "$NUM_PROMPTS" "$INF_JSON" "$inf_rps" "$inf_m" "$inf_dur" "$inf_hit" "$joined" "inf_lock"
    log "[backtest] <${joined}s: rate=inf rps=$inf_rps (inf 已满足, 锁定)"
  fi

  cur="$inf_rps"; searches=0
  while (( ${#pending[@]} > 0 && searches <= MAX_TRIALS )); do
    searches=$(( searches + 1 ))
    # 放大回测请求池: pool = max(best_np, ceil(rate × pool_sec)), 否则限速下几个请求
    # 发完即止, 实际并发过低会低估 TTFT, 使 SLA 结论偏乐观
    if [[ "$BACKTEST_POOL_SEC" != "0" ]]; then
      NUM_PROMPTS=$("$PYTHON_BIN" -c "import math;print(max(int(float('$best_np')), int(math.ceil(float('$cur')*float('$BACKTEST_POOL_SEC')))))")
    else
      NUM_PROMPTS="$best_np"
    fi
    json="${LOG_DIR}/${tag}_r${cur}.jsonl"; clog="${LOG_DIR}/${tag}_r${cur}.log"
    log "[descend] rate=$cur pool=$NUM_PROMPTS 待判定 SLA: ${pending[*]}"
    if (( DRY_RUN )); then m="0 0 0 0 0"; else
      run_trial "$cur" "$json" "$clog" || warn "trial rc=$? 继续"
      m=$(pick_metrics "$json")
    fi
    read -r rps mm dur done_ hitp <<< "$m"
    CUR_STAGE="descend"
    still=(); met=()
    for tgt_s in "${pending[@]}"; do
      tgt_ms=$("$PYTHON_BIN" -c "print(int(float(${tgt_s})*1000))")
      if meet "$mm" "$tgt_ms"; then met+=("$tgt_s"); else still+=("$tgt_s"); fi
    done
    if (( ${#met[@]} > 0 )); then
      # 锁定: 一个 rate 只落一行, target_s 合并 (不再额外写一条 descend 通用行, 避免重复)
      joined=$(printf '%s|' "${met[@]}"); joined="${joined%|}"
      back_row "$cur" "$NUM_PROMPTS" "$json" "$rps" "$mm" "$dur" "$hitp" "$joined" "descend_lock"
      log "[backtest] <${joined}s: rate=$cur 锁定 (${SLA_METRIC}=$mm)"
    else
      record "$cur" "$rps" "$mm" "$dur" "$done_" "$hitp"   # 未锁定任何档: 仅记录搜索点
    fi
    pending=("${still[@]+"${still[@]}"}")
    next=$(fstep "$cur" "$RATE_STEP")
    [[ "$next" == "$cur" ]] && break
    cur="$next"
  done

  if (( ${#pending[@]} > 0 )); then
    joined=$(printf '%s|' "${pending[@]}"); joined="${joined%|}"
    back_row "$cur" "$NUM_PROMPTS" "$json" "$rps" "$mm" "$dur" "$hitp" "$joined" "not_found"
    warn "[backtest] <${joined}s 未找到满足点 (rate 降到 $cur 仍不满足)"
  fi
done

log "完成。汇总: $ALL_TSV"
log "     扫描: $NP_TSV  单点: $SCAN_TSV  回测: $BACK_TSV"
(( DRY_RUN == 1 )) || column -t -s $'\t' "$ALL_TSV"
