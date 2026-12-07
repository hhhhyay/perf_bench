#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${repo_root}/sglang/sglc_bs_helpers.sh"

assert_eq() {
  local expected="$1" actual="$2" label="$3"
  if [[ "${actual}" != "${expected}" ]]; then
    printf 'FAIL: %s expected=<%s> actual=<%s>\n' "${label}" "${expected}" "${actual}" >&2
    exit 1
  fi
}

assert_eq '1 2 4 8 16 32 ' "$(cap_auto_bs_list '1 2 4 8 16 32' '')" 'empty cap'
assert_eq '1 2 4 8 16 ' "$(cap_auto_bs_list '1 2 4 8 16 32' 16)" 'cap 16'
# 用户上限 12 时不得再保留理论最大点 16 (MAX_TEST_PER_DP_BS 是硬上限)
assert_eq '1 2 4 8 12 ' "$(cap_auto_bs_list '1 2 4 8 16' 12)" 'cap at user limit, insert missing boundary'
assert_eq '1 2 4 8 16 ' "$(cap_auto_bs_list '1 2 4 8 16' 64)" 'do not expand theory'
# 上限低于所有基础点时: 保留 BS1, 同时插入用户指定的上限 2
assert_eq '1 2 ' "$(cap_auto_bs_list '4 8 16' 2)" 'keep BS1 and explicit user cap'
printf 'PASS: sglc BS cap helper\n'
