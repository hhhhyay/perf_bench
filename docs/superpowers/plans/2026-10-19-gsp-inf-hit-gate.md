# GSP inf 命中率硬门槛 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让 GSP 每个 case 先通过 `inf` cache 命中率验收，并自动在 `32,16,8` groups 中选择最大可用配置，再从该 `inf` 实际 RPS 向下寻找满足 TTFT/TPOT 的最大合规 RPS。

**Architecture:** 保持现有单文件 shell 编排和官方 `sglang.bench_serving` workload。为每个 case 引入当前选定的 groups 状态；先执行 groups 候选的 `inf` baseline，选中通过命中率的最大候选后才执行有限请求率。summary 逻辑同时读取 baseline 和有限 trial，只有两者都满足约束才输出 `MEET`。

**Tech Stack:** Bash、内嵌 Python CSV 处理、SGLang `bench_serving`、PowerShell/Git Bash 验证。

## Global Constraints

- `GSP_PROMPTS_PER_GROUP` 固定为 `16`，不能随 groups 自动变化。
- groups 候选默认顺序为 `32,16,8`，保留显式配置入口。
- 不自动增加 `--max-concurrency`。
- 实际命中率必须来自官方 `--cache-report`，容差默认 `0.5` 个百分点。
- 请求率保留两位小数，最小 finite-rate 步长不低于 `0.1 req/s`。
- 保留全部 baseline/finite 日志和 CSV 行，不能用低速 trial 覆盖失败的 `inf`。

---

### Task 1: Add per-case groups candidate state

**Files:**
- Modify: `sglang/gsp_prefix_bench.sh:10-26,262-365,369-410`
- Modify: `README.md:85-145,245-260`

**Interfaces:**
- Consumes: `GSP_NUM_GROUPS`, optional `GSP_NUM_GROUPS_CANDIDATES`, existing `--case` values.
- Produces: validated `GROUP_CANDIDATES`, selected `CASE_GSP_NUM_GROUPS`, and `CASE_NUM_PROMPTS` used by command construction and CSV rows.

- [ ] **Step 1: Add candidate parsing and validation**

Add `GSP_NUM_GROUPS_CANDIDATES` with default `32,16,8`. If `GSP_NUM_GROUPS` is explicitly provided, use it as a single candidate for backward-compatible fixed-group runs. Validate candidates as positive integers, deduplicate them while preserving descending input order, require `GSP_PROMPTS_PER_GROUP >= 2`, and keep prompts per group at `16` by default.

- [ ] **Step 2: Thread selected groups through case parsing and command output**

Keep input/output-derived lengths based on the selected prompts-per-group value. Recompute `CASE_NUM_PROMPTS=CASE_GSP_NUM_GROUPS*GSP_PROMPTS_PER_GROUP` whenever a candidate is selected. Make `print_case`, command construction, CSV append, and log naming use the selected per-case groups rather than the global default.

- [ ] **Step 3: Document the candidate behavior**

Document `GSP_NUM_GROUPS_CANDIDATES`, explicit fixed-group behavior, the `32 -> 16 -> 8` fallback, and the fact that groups change total request count while prompts per group stays fixed.

- [ ] **Step 4: Run shell syntax and dry-run checks**

Run `bash -n sglang/gsp_prefix_bench.sh` and a `--dry-run` case with `GSP_NUM_GROUPS_CANDIDATES=16,8`; verify the printed commands contain `--gsp-num-groups 16` or `8` and `--num-prompts 256` or `128`.

- [ ] **Step 5: Commit the groups-state change**

```bash
git add sglang/gsp_prefix_bench.sh README.md
git commit -m "支持GSP inf命中率的groups自动降级"
```

### Task 2: Enforce inf baseline hit-rate gate and summary fields

**Files:**
- Modify: `sglang/gsp_prefix_bench.sh:565-827,890-947`
- Modify: `README.md:85-146`

**Interfaces:**
- Consumes: per-case groups candidates, baseline trial rows, finite trial rows, hit-rate tolerance.
- Produces: baseline status, selected groups metadata, baseline RPS/hit-rate/duration in `gsp_prefix_summary.csv`.

- [ ] **Step 1: Add baseline fields to the summary schema**

Add `selected_gsp_num_groups`, `selected_gsp_prompts_per_group`, `selected_num_prompts`, `baseline_actual_rps`, `baseline_actual_cache_hit_rate_pct`, `baseline_hit_rate_delta_pct`, `baseline_mean_ttft_ms`, `baseline_duration_s`, and `baseline_status` to the summary CSV.

- [ ] **Step 2: Make the execution loop select the largest passing baseline**

For each case, run `inf` for candidates in order. A candidate passes only when the command exits successfully and `actual_cache_hit_rate_pct` exists within tolerance. Stop at the first passing candidate, retain its baseline row, then generate finite-rate candidates from its actual RPS. If all candidates fail, skip finite rates and preserve all logs.

- [ ] **Step 3: Gate finite-rate selection on the selected baseline**

Update the embedded summary logic so no finite row can produce `MEET` unless the case baseline status is `PASS`. For passing baselines, require finite-row cache hit, TTFT, and TPOT conditions before selecting the maximum actual RPS. Use explicit statuses `BASELINE_FAILED`, `BASELINE_NO_CACHE_REPORT`, `BASELINE_HIT_RATE_MISMATCH`, `NO_MEET`, and `MEET`.

- [ ] **Step 4: Add fixture-level regression checks**

Create a small CSV fixture test that covers: `32` baseline mismatch then `16` baseline pass; all baselines mismatch while a finite row passes; and baseline plus finite row both pass. Assert selected groups and summary statuses/fields, especially that a finite-only pass never becomes `MEET`.

- [ ] **Step 5: Run local verification**

Run the fixture checks, `bash -n`, and `--dry-run`. Inspect generated CSV headers and verify baseline metadata is present and the plotting input excludes non-`MEET` rows.

- [ ] **Step 6: Commit the gate change**

```bash
git add sglang/gsp_prefix_bench.sh README.md tests
git commit -m "要求GSP inf命中率通过后再筛选容量"
```

### Task 3: Revalidate on 811 and report the capacity result

**Files:**
- Modify: `README.md:85-105`
- Read: `/all_result/bench_gsp_prefix_*/gsp_prefix_trials.csv` and `gsp_prefix_summary.csv` inside `m09r3n06/gbj_pc`

**Interfaces:**
- Consumes: updated script, existing Qwen3-8B service on the isolated validation port, selected groups and rate sweep logs.
- Produces: truthful per-case report containing selected groups, request count, `inf` RPS/hit rate, finite-rate RPS/hit rate, TTFT/TPOT, duration, and status.

- [ ] **Step 1: Read-only preflight**

Verify `m09r3n06`, container `gbj_pc`, service health, port, model path, and available device without touching the existing service on port 3001.

- [ ] **Step 2: Run the updated script on an isolated port/device**

Use official `generated-shared-prefix`, `--gsp-input-ids`, `--gsp-ordered`, `--flush-cache`, and `--cache-report`; do not set `--max-concurrency`. Preserve logs and CSVs under a new `RUN_ID`.

- [ ] **Step 3: Verify every case**

Require each selected groups baseline to meet the target hit rate, then verify the reported finite-rate result meets hit rate and requested SLA. Mark any failed case explicitly instead of substituting a previous 0.20 result.

- [ ] **Step 4: Update README with measured evidence**

Replace the old low-speed-only acceptance wording with the selected groups and both baseline/finite evidence. Keep calibration values only where the new official `cache-report` rerun confirms them.

- [ ] **Step 5: Final checks and commit**

Run `git diff --check`, inspect status for unrelated untracked artifacts, commit only the script/README/tests, and report the remote node/container/port and exact result paths.
