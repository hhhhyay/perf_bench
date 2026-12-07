#!/usr/bin/env bash
# prof_capture.sh --per-dp-bs 换算的自动化检查 (dry-run, 不连服务、不抓 trace)。
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
script="${repo_root}/sglang/prof_capture.sh"

assert_contains() {
  local haystack="$1" needle="$2" label="$3"
  if [[ "${haystack}" != *"${needle}"* ]]; then
    printf 'FAIL: %s 未找到 <%s>\n%s\n' "${label}" "${needle}" "${haystack}" >&2
    exit 1
  fi
}

out="$(DP_SIZE=8 bash "${script}" --mode decode --case '64k,1k,0' \
  --per-dp-bs 8 --base-url http://127.0.0.1:1 \
  --output-dir /tmp/prof_dpbs_dryrun --dry-run 2>&1)"

assert_contains "${out}" 'dp_size 来自环境变量: 8' 'dp_size 探测'
assert_contains "${out}" 'per_dp_bs=8 × dp_size=8 → 全局 bs=64, load-need=64' '换算日志'
assert_contains "${out}" '--max-concurrency 64' '驱动命令全局并发'
assert_contains "${out}" 'bs=64' '运行摘要全局并发'

# 未给 --per-dp-bs 时必须保持原行为: --bs 是全局并发
out2="$(bash "${script}" --mode decode --case '64k,1k,0' --bs 32 \
  --base-url http://127.0.0.1:1 \
  --output-dir /tmp/prof_bs_dryrun --dry-run 2>&1)"
assert_contains "${out2}" '--max-concurrency 32' '原生 --bs 向后兼容'

printf 'PASS: prof_capture per-dp-bs 换算与原生 --bs 兼容\n'
