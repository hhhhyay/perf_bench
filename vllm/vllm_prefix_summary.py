#!/usr/bin/env python3
"""Build the vLLM prefix-hit summary TSV from trial rows."""

import csv
import math
import sys


def num(row, key):
    try:
        value = float(row.get(key, ""))
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def main():
    trials_path, summary_path = sys.argv[1:3]
    try:
        with open(trials_path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    except OSError:
        rows = []

    fields = [
        "case_name", "input", "output", "specified_hit_rate_pct",
        "actual_hit_rate_pct", "hit_rate_delta_pct", "hit_rate_status",
        "prefix_len/context_len", "num_prompts", "cold_misses", "block_size",
        "SLO", "max_concurrency", "request_rate", "rps", "duration_s",
        "input_throughput_tok_s", "output_throughput_tok_s", "total_throughput_tok_s",
        "mean_ttft_ms", "p95_ttft_ms", "p99_ttft_ms",
        "mean_tpot_ms", "p95_tpot_ms", "p99_tpot_ms",
        "mean_itl_ms", "p99_itl_ms", "mean_e2el_ms", "p99_e2el_ms",
        "cache_hits_delta", "cache_queries_delta", "kv_cache_tokens", "dp_size",
        "log_file",
    ]

    out = []
    for row in rows:
        if row.get("exit_code", "") != "0":
            continue
        out.append({
            "case_name": row.get("case_id", ""),
            "input": row.get("input", ""),
            "output": row.get("output", ""),
            "specified_hit_rate_pct": row.get("specified_hit_rate_pct", ""),
            "actual_hit_rate_pct": row.get("actual_hit_rate_pct", ""),
            "hit_rate_delta_pct": row.get("hit_rate_delta_pct", ""),
            "hit_rate_status": row.get("hit_rate_status", ""),
            "prefix_len/context_len": f"{row.get('prefix_len','')}/{row.get('context_len','')}",
            "num_prompts": row.get("num_prompts", ""),
            "cold_misses": row.get("cold_misses", ""),
            "block_size": row.get("block_size", ""),
            "SLO": row.get("slo_status", ""),
            "max_concurrency": row.get("max_concurrency", ""),
            "request_rate": row.get("configured_request_rate", ""),
            "rps": row.get("actual_rps", ""),
            "duration_s": row.get("benchmark_duration_s", ""),
            "input_throughput_tok_s": (
                f"{num(row,'total_input_tokens')/num(row,'benchmark_duration_s'):.1f}"
                if num(row, "total_input_tokens") and num(row, "benchmark_duration_s") else ""
            ),
            "output_throughput_tok_s": row.get("output_throughput", ""),
            "total_throughput_tok_s": row.get("total_throughput", ""),
            "mean_ttft_ms": row.get("mean_ttft_ms", ""),
            "p95_ttft_ms": row.get("p95_ttft_ms", ""),
            "p99_ttft_ms": row.get("p99_ttft_ms", ""),
            "mean_tpot_ms": row.get("mean_tpot_ms", ""),
            "p95_tpot_ms": row.get("p95_tpot_ms", ""),
            "p99_tpot_ms": row.get("p99_tpot_ms", ""),
            "mean_itl_ms": row.get("mean_itl_ms", ""),
            "p99_itl_ms": row.get("p99_itl_ms", ""),
            "mean_e2el_ms": row.get("mean_e2el_ms", ""),
            "p99_e2el_ms": row.get("p99_e2el_ms", ""),
            "cache_hits_delta": row.get("cache_hits_delta", ""),
            "cache_queries_delta": row.get("cache_queries_delta", ""),
            "kv_cache_tokens": row.get("kv_cache_tokens", ""),
            "dp_size": row.get("dp_size", ""),
            "log_file": row.get("log_file", ""),
        })

    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(out)
    print(f"[INFO] summary: {summary_path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
