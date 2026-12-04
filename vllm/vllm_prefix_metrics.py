#!/usr/bin/env python3
"""Parse vLLM `bench serve` logs and /metrics snapshots into trial rows.

指标口径对齐 vllmc.sh + sglang/gsp_prefix_metrics.py:
- TTFT/TPOT/ITL/E2EL 及分位数来自 benchmark 输出;
- prefix 命中率是 token 级: prefix_cache_hits_total / prefix_cache_queries_total 的 delta;
- 容量字段 (KV_TOKENS/DP_SIZE/block_size) 来自 /metrics cache_config_info。
"""

import csv
import json
import math
import os
import re
import sys

ALIASES = {
    "Successful requests": "successful_requests",
    "Failed requests": "failed_requests",
    "Benchmark duration (s)": "benchmark_duration_s",
    "Total input tokens": "total_input_tokens",
    "Total generated tokens": "total_generated_tokens",
    "Request throughput (req/s)": "request_throughput",
    "Output token throughput (tok/s)": "output_throughput",
    "Peak output token throughput (tok/s)": "peak_output_throughput",
    "Peak concurrent requests": "peak_concurrency",
    "Total token throughput (tok/s)": "total_throughput",
    "Mean TTFT (ms)": "mean_ttft_ms",
    "Median TTFT (ms)": "p50_ttft_ms",
    "P50 TTFT (ms)": "p50_ttft_ms",
    "P95 TTFT (ms)": "p95_ttft_ms",
    "P99 TTFT (ms)": "p99_ttft_ms",
    "Mean TPOT (ms)": "mean_tpot_ms",
    "Median TPOT (ms)": "p50_tpot_ms",
    "P95 TPOT (ms)": "p95_tpot_ms",
    "P99 TPOT (ms)": "p99_tpot_ms",
    "Mean ITL (ms)": "mean_itl_ms",
    "Median ITL (ms)": "p50_itl_ms",
    "P95 ITL (ms)": "p95_itl_ms",
    "P99 ITL (ms)": "p99_itl_ms",
    "Mean E2EL (ms)": "mean_e2el_ms",
    "Median E2EL (ms)": "p50_e2el_ms",
    "P95 E2EL (ms)": "p95_e2el_ms",
    "P99 E2EL (ms)": "p99_e2el_ms",
}

TRIAL_FIELDS = [
    "case_id", "input", "output", "specified_hit_rate_pct", "prefix_len", "context_len",
    "num_prompts", "cold_misses", "block_size", "theoretical_hit_rate_pct",
    "actual_hit_rate_pct", "hit_rate_delta_pct", "hit_rate_status",
    "ttft_metric", "ttft_targets_s", "tpot_metric", "tpot_target_ms", "slo_status",
    "configured_request_rate", "max_concurrency", "search_phase", "exit_code",
    "actual_rps", "successful_requests", "failed_requests", "benchmark_duration_s",
    "request_throughput", "output_throughput", "peak_output_throughput",
    "total_throughput", "peak_concurrency", "total_input_tokens", "total_generated_tokens",
    "mean_ttft_ms", "p50_ttft_ms", "p95_ttft_ms", "p99_ttft_ms",
    "mean_tpot_ms", "p50_tpot_ms", "p95_tpot_ms", "p99_tpot_ms",
    "mean_itl_ms", "p50_itl_ms", "p95_itl_ms", "p99_itl_ms",
    "mean_e2el_ms", "p50_e2el_ms", "p95_e2el_ms", "p99_e2el_ms",
    "cache_queries_delta", "cache_hits_delta", "kv_cache_tokens", "dp_size",
    "log_file", "metrics_before", "metrics_after",
]

NUMBER = re.compile(r"^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?%?$")


def convert(value):
    value = value.strip()
    if value.endswith("%"):
        value = value[:-1].strip()
    if NUMBER.fullmatch(value):
        parsed = float(value)
        if math.isfinite(parsed):
            return int(parsed) if parsed.is_integer() else parsed
    return value


def parse_bench_log(path):
    values = {}
    try:
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        return values
    for line in lines:
        if ":" not in line:
            continue
        label, raw = line.split(":", 1)
        label = label.strip()
        if label in ALIASES:
            values[ALIASES[label]] = convert(raw)
    return values


def _sum_metric(text, metric_name):
    """Sum a prometheus counter across all label sets (engines/models)."""
    total = 0.0
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith(metric_name + "{"):
            continue
        value = line.rsplit(" ", 1)[-1].strip()
        try:
            number = float(value)
        except ValueError:
            continue
        if math.isfinite(number):
            total += number
    return total


def parse_metrics_snapshot(path):
    """Extract cache counters and capacity info from a /metrics text file."""
    result = {"cache_queries": None, "cache_hits": None,
              "kv_cache_tokens": None, "block_size": None, "dp_size": None}
    try:
        text = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return result

    queries = _sum_metric(text, "vllm:prefix_cache_queries_total")
    hits = _sum_metric(text, "vllm:prefix_cache_hits_total")
    result["cache_queries"] = queries
    result["cache_hits"] = hits

    engine_labels = set()
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith("vllm:"):
            continue
        match = re.search(r'engine="([^"]+)"', line)
        if match:
            engine_labels.add(match.group(1))
    result["dp_size"] = len(engine_labels) if engine_labels else None

    for line in text.splitlines():
        if "cache_config_info" in line and "{" in line:
            match = re.search(r'block_size="?(\d+)"?', line)
            if match:
                result["block_size"] = int(match.group(1))
            match = re.search(r'num_gpu_blocks="?(\d+)"?', line)
            if match and result["block_size"]:
                result["kv_cache_tokens"] = int(match.group(1)) * result["block_size"]
            break
    return result


def compute_hit_rate(before_path, after_path):
    """Return (queries_delta, hits_delta, hit_rate_pct, block_size, kv_tokens, dp_size)."""
    before = parse_metrics_snapshot(before_path)
    after = parse_metrics_snapshot(after_path)
    q = None
    h = None
    if before["cache_queries"] is not None and after["cache_queries"] is not None:
        q = after["cache_queries"] - before["cache_queries"]
    if before["cache_hits"] is not None and after["cache_hits"] is not None:
        h = after["cache_hits"] - before["cache_hits"]
    rate = (100.0 * h / q) if (q and h is not None and q > 0) else None
    return (q, h, rate, after["block_size"], after["kv_cache_tokens"], after["dp_size"])


def append_trial(argv):
    (path, case_id, input_raw, output_raw, target_hit, prefix_len, context_len,
     num_prompts, cold_misses, block_size, theory_hit, ttft_metric, ttft_targets,
     tpot_metric, tpot_target, request_rate, phase, max_concurrency, log_file,
     exit_code, metrics_raw, hit_raw) = argv
    try:
        metrics = json.loads(metrics_raw)
    except json.JSONDecodeError:
        metrics = {}
    try:
        hit = json.loads(hit_raw)
    except json.JSONDecodeError:
        hit = {}

    row = {key: "" for key in TRIAL_FIELDS}
    row.update({
        "case_id": case_id, "input": input_raw, "output": output_raw,
        "specified_hit_rate_pct": target_hit, "prefix_len": prefix_len,
        "context_len": context_len, "num_prompts": num_prompts,
        "cold_misses": cold_misses, "block_size": block_size,
        "theoretical_hit_rate_pct": theory_hit,
        "ttft_metric": ttft_metric, "ttft_targets_s": ttft_targets,
        "tpot_metric": tpot_metric, "tpot_target_ms": tpot_target,
        "configured_request_rate": request_rate, "search_phase": phase,
        "max_concurrency": max_concurrency, "exit_code": exit_code, "log_file": log_file,
        "metrics_before": hit.get("before", ""), "metrics_after": hit.get("after", ""),
    })
    row.update({key: value for key, value in metrics.items() if key in TRIAL_FIELDS})

    q, h = hit.get("queries_delta"), hit.get("hits_delta")
    rate = hit.get("hit_rate_pct")
    row["cache_queries_delta"] = q if q is not None else ""
    row["cache_hits_delta"] = h if h is not None else ""
    row["kv_cache_tokens"] = hit.get("kv_cache_tokens") if hit.get("kv_cache_tokens") is not None else ""
    row["dp_size"] = hit.get("dp_size") if hit.get("dp_size") is not None else ""
    row["actual_hit_rate_pct"] = f"{rate:.4f}" if rate is not None else ""
    row["actual_rps"] = metrics.get("request_throughput", "")
    if rate is not None and theory_hit not in ("", None):
        delta = rate - float(theory_hit)
        row["hit_rate_delta_pct"] = f"{delta:.4f}"
        row["hit_rate_status"] = "OK" if abs(delta) <= 1.5 else "HIT_RATE_MISMATCH"
    else:
        row["hit_rate_status"] = "NO_DATA"

    def as_float(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    target_values = [as_float(v) for v in str(ttft_targets).split("|") if v != ""]
    metric_value = as_float(metrics.get(ttft_metric))
    tpot_value = as_float(metrics.get(tpot_metric))
    tpot_target_value = as_float(tpot_target)
    if target_values and metric_value is not None:
        ttft_ok = any(metric_value <= target * 1000.0 for target in target_values)
        tpot_ok = (tpot_value is not None and tpot_target_value is not None
                   and tpot_value <= tpot_target_value)
        row["slo_status"] = "MEET" if (ttft_ok and tpot_ok) else "NO_MEET"
    else:
        row["slo_status"] = "N/A"

    rows = []
    if os.path.exists(path):
        try:
            with open(path, newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
        except (OSError, csv.Error):
            rows = []
    key = (case_id, request_rate, phase, prefix_len, context_len, num_prompts)
    rows = [r for r in rows if (
        r.get("case_id", ""), r.get("configured_request_rate", ""),
        r.get("search_phase", ""), r.get("prefix_len", ""),
        r.get("context_len", ""), r.get("num_prompts", "")
    ) != key]
    rows.append(row)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if len(sys.argv) < 3:
        raise SystemExit(
            "usage: vllm_prefix_metrics.py parse-log LOG | parse-metrics FILE | "
            "hit-rate BEFORE AFTER | append-trial ARGS..."
        )
    command = sys.argv[1]
    if command == "parse-log":
        print(json.dumps(parse_bench_log(sys.argv[2]), ensure_ascii=False, separators=(",", ":")))
    elif command == "parse-metrics":
        print(json.dumps(parse_metrics_snapshot(sys.argv[2]), ensure_ascii=False, separators=(",", ":")))
    elif command == "hit-rate":
        q, h, rate, block, kv, dp = compute_hit_rate(sys.argv[2], sys.argv[3])
        print(json.dumps({
            "queries_delta": q, "hits_delta": h, "hit_rate_pct": rate,
            "block_size": block, "kv_cache_tokens": kv, "dp_size": dp,
        }, ensure_ascii=False, separators=(",", ":")))
    elif command == "append-trial":
        append_trial(sys.argv[2:])
    else:
        raise SystemExit(f"unknown command: {command}")


if __name__ == "__main__":
    main()
