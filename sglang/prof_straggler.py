#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨 rank 对齐 torch profiler trace, 识别 MoE/EP 场景的拖累 rank。

用法:
    # 单节点
    python3 sglang/prof_straggler.py <trace_dir> [--bs 8] [--label NAME]

    # 双节点对比 (例: nmz106 vs nmz9, 只比 bs=8)
    python3 sglang/prof_straggler.py <dir_a> --compare-with <dir_b> \
        --label nmz106 --compare-label nmz9 --bs 8

原理:
  SGLang 投机解码下, 每个 decode step 写两条 user_annotation:
  `step[DRAFT bs=N]` 和 `step[VERIFY bs=N]`。所以 --num-steps 10 抓的是
  10 个 decode step, 但 trace 里有 20 条 annotation。报告里明确区分两者。

  跨 rank 按 index 对齐 (不受 CPU/GPU 时钟域漂移影响), 只保留所有 rank 的 bs
  都等于 --bs 的 step (爬坡期 bs=0/1/2/5/6/7 会排除), 然后分解每个 rank 在
  该 step 内的本地计算 comp_ms / 通信 comm_ms / step 墙钟 step_dur。

  EP 同步语义下最晚到达同步点的 rank 拖累其余 rank。判定依据是 step 墙钟时长
  最长者; comp_ms / dispatch_off 作为辅助证据展示, 不参与判定。
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import html
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

try:
    from prof_analyze import is_comm, classify_comm
except ImportError:  # 允许从仓库根以 -m 方式调用
    from sglang.prof_analyze import is_comm, classify_comm


STEP_RE = re.compile(r"step\[([A-Z]+)\s+bs=(\d+)\]")
TP_RE = re.compile(r"TP-?(\d+)", re.I)


def read_events(path):
    """读 trace.json.gz 的 traceEvents。工业 trace 是带缩进的多行 JSON。"""
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            txt = f.read()
    except (OSError, EOFError) as exc:
        print(f"[WARN] 读取 {path} 失败: {exc}", file=sys.stderr)
        return []
    marker = '"traceEvents"'
    i = txt.find(marker)
    if i < 0:
        return []
    start = txt.find("[", i + len(marker))
    if start < 0:
        return []
    try:
        return json.JSONDecoder().raw_decode(txt[start:])[0]
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"[WARN] 解析 {path} 失败: {exc}", file=sys.stderr)
        return []


def rank_key(path):
    m = TP_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else os.path.basename(path)


def extract_steps(path):
    """返回 (rank, steps, kernels)。steps: [{ts,dur,phase,bs}], kernels: [(ts,dur,name)]。"""
    evs = read_events(path)
    steps = []
    kernels = []
    for e in evs:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat")
        if cat == "user_annotation":
            m = STEP_RE.search(e.get("name", ""))
            if m:
                steps.append({
                    "ts": float(e.get("ts", 0)),
                    "dur": float(e.get("dur") or 0),
                    "phase": m.group(1),
                    "bs": int(m.group(2)),
                })
        elif cat == "kernel":
            dur = float(e.get("dur") or 0)
            if dur > 0:
                kernels.append((float(e.get("ts", 0)), dur, e.get("name", "")))
    steps.sort(key=lambda x: x["ts"])
    return rank_key(path), steps, kernels


def align_steps(per_rank, tol_us=800.0):
    """跨 rank 对齐同一 step。

    优先按 index 对齐: SGLang 每个 scheduler rank 每步都写 annotation, 各 rank 的
    step 序列严格一一对应, 不受 CPU/GPU 时钟域漂移影响 (老抓包里 annotation 比
    kernel 早约 5s, 按绝对时间会全部落空)。仅当各 rank 步数不同时才退化为时间戳聚类。
    """
    counts = {len(steps) for _, steps, _ in per_rank}
    if len(counts) == 1:
        n = counts.pop()
        return [[(rank, steps[i]) for rank, steps, _ in per_rank] for i in range(n)]

    all_steps = []
    for rank, steps, _ in per_rank:
        for s in steps:
            all_steps.append((s["ts"], rank, s))
    all_steps.sort(key=lambda x: x[0])
    groups, cur, center = [], [], None
    for ts, rank, s in all_steps:
        if not cur or (center is not None and abs(ts - center) <= tol_us):
            cur.append((rank, s))
            center = ts if center is None else (center * (len(cur) - 1) + ts) / len(cur)
        else:
            groups.append(cur)
            cur, center = [(rank, s)], ts
    if cur:
        groups.append(cur)
    return groups


def clock_offset(steps, kernels):
    """检测 annotation 与 kernel 的时钟域偏移 (us)。

    老抓包里 CPU annotation 比 GPU kernel 早约 5s, 直接按时间戳匹配会全部落空。
    用首个 DRAFT step 起点与首个 dispatch kernel 起点的差估计偏移量。
    """
    if not steps or not kernels:
        return 0.0
    a = min(s["ts"] for s in steps)
    d = min((ts for ts, _, n in kernels if "dispatch" in n.lower()), default=None)
    if d is None:
        d = min(ts for ts, _, _ in kernels)
    delta = d - a
    # 合理偏移应在 0~30s; 超过说明本来就是同一时钟域 (dispatch 在 step 之后)
    return delta if 0 < delta < 30_000_000 else 0.0


def decompose(step, kernels, offset=0.0):
    """分解一个 rank 在 step 窗口内的耗时。

    offset: annotation → kernel 的时钟域偏移 (us), 由 clock_offset() 估计。
    """
    s = step["ts"] + offset
    e = s + step["dur"]
    ks = [(ts, dur, name) for ts, dur, name in kernels if s <= ts < e]
    if not ks:
        return {"step_dur_us": step["dur"], "comp_ms": 0.0, "comm_ms": 0.0,
                "wait_ms": max(0.0, step["dur"]) / 1000.0, "dispatch_off_ms": 0.0,
                "dispatch_ms": 0.0, "combine_ms": 0.0, "n_dispatch": 0, "n_combine": 0}
    comp = sum(d for _, d, n in ks if not is_comm(n))
    comm = sum(d for _, d, n in ks if is_comm(n))
    dispatch = [(ts, d) for ts, d, n in ks if "dispatch" in n.lower()]
    combine = [(ts, d) for ts, d, n in ks if "combine" in n.lower()]
    first_disp = min((ts for ts, _ in dispatch), default=None)
    off = (first_disp - s) if first_disp is not None else 0.0
    sub = {}
    for _, d, n in ks:
        if is_comm(n):
            k = classify_comm(n)
            sub[k] = sub.get(k, 0.0) + d
    return {
        "step_dur_us": step["dur"],
        "comp_ms": comp / 1000.0,
        "comm_ms": comm / 1000.0,
        "wait_ms": max(0.0, step["dur"] - comp - comm) / 1000.0,
        "dispatch_off_ms": off / 1000.0,
        "dispatch_ms": sub.get("dispatch", 0.0) / 1000.0,
        "combine_ms": sub.get("combine", 0.0) / 1000.0,
        "n_dispatch": len(dispatch),
        "n_combine": len(combine),
    }


def analyze(trace_dir, bs):
    paths = sorted(glob.glob(os.path.join(trace_dir, "*.trace.json.gz")))
    if not paths:
        raise SystemExit(f"[ERROR] {trace_dir} 没有 *.trace.json.gz")
    per_rank = [extract_steps(p) for p in paths]
    print(f"[INFO] {len(per_rank)} ranks, {sum(len(s) for _, s, _ in per_rank)} steps total")

    groups = align_steps(per_rank)
    kmap = {rank: kernels for rank, _, kernels in per_rank}
    offmap = {rank: clock_offset(steps, kernels) for rank, steps, kernels in per_rank}
    offs = sorted(set(round(v / 1000) for v in offmap.values()))
    print(f"[INFO] 时钟域偏移估计 (ms): {offs}")
    rows = []
    skipped = 0
    for g in groups:
        ranks = sorted(g)
        steps = [s for r, s in g]
        # 只要 bs 匹配的 step; 若组内 rank 数不足或 bs 混合则跳过
        if len(ranks) != len(per_rank) or any(s["bs"] != bs for s in steps):
            skipped += 1
            continue
        phase = steps[0]["phase"]
        rec = {"phase": phase, "bs": bs, "ranks": {}}
        for rank, step in g:
            rec["ranks"][rank] = decompose(step, kmap[rank], offmap[rank])
        # 归因: EP 同步语义下, step 墙钟最长的 rank 决定整批时间, 即拖累者。
        # comp_ms / dispatch_off 作为辅助证据展示, 不参与判定 (老抓包时钟域漂移会让它们失真)。
        rks = sorted(rec["ranks"])
        durs = {r: rec["ranks"][r]["step_dur_us"] for r in rks}
        comps = {r: rec["ranks"][r]["comp_ms"] for r in rks}
        offs = {r: rec["ranks"][r]["dispatch_off_ms"] for r in rks}
        slowest = max(durs, key=durs.get)
        comp_top = max(comps, key=comps.get)
        off_top = max(offs, key=offs.get)
        median_dur = statistics.median(durs.values())
        rec["straggler"] = slowest
        rec["evidence"] = {"comp_top": comp_top, "off_top": off_top}
        # 只有慢多少超过 2% 才算有效拖累, 否则视为均衡
        rec["penalty_ms"] = (durs[slowest] - median_dur) / 1000.0
        rec["is_significant"] = (durs[slowest] - median_dur) > 0.02 * median_dur
        rec["median_step_ms"] = median_dur / 1000.0
        rows.append(rec)

    print(f"[INFO] 对齐 {len(groups)} 组, 保留 bs={bs} 的 {len(rows)} 条 annotation, "
          f"排除 {skipped} 组")
    if not rows:
        raise SystemExit(f"[ERROR] 没有 bs={bs} 的完整 step。可用 bs: "
                         f"{sorted({s['bs'] for _, ss, _ in per_rank for s in ss})}")
    all_steps = [s for _, ss, _ in per_rank for s in ss]
    phase_all = Counter(s["phase"] for s in all_steps)
    bs_all = Counter(s["bs"] for s in all_steps)
    info = {
        "total_ann_per_rank": max(len(ss) for _, ss, _ in per_rank),
        "phase_all": dict(phase_all),
        "bs_all": dict(sorted(bs_all.items())),
        "excluded": skipped,
        "groups": len(groups),
        "n_rank": len(per_rank),
    }
    return rows, sorted(kmap), info


def summarize(rows, ranks):
    """按 rank 汇总拖累次数与代价, 返回 (tally, total_penalty, n_step)。"""
    tally = {r: {"count": 0, "penalty": 0.0, "step_ms": [], "comp_ms": [], "off_ms": []}
             for r in ranks}
    for rec in rows:
        tally[rec["straggler"]]["count"] += 1
        tally[rec["straggler"]]["penalty"] += rec["penalty_ms"]
        for r in ranks:
            d = rec["ranks"][r]
            tally[r]["step_ms"].append(d["step_dur_us"] / 1000.0)
            tally[r]["comp_ms"].append(d["comp_ms"])
            tally[r]["off_ms"].append(d["dispatch_off_ms"])
    total_penalty = sum(rec["penalty_ms"] for rec in rows)
    # 一个 decode step = DRAFT + VERIFY 两条 annotation
    n_step = sum(1 for r in rows if r["phase"] == "DRAFT")
    return tally, total_penalty, n_step


def read_client_tpot(trace_dir):
    """从 perf_pass/driver.jsonl 读客户端 TPOT, 取最后一条有效记录。

    一次 prof_capture 可能留下多条 perf 记录 (含 fake-prefill 的 warmup 条,
    mean_tpot_ms 只有零点几 ms)。这里取 tpot > 1ms 的最后一条, 即正常负载。
    """
    for p in (os.path.join(trace_dir, "perf_pass", "driver.jsonl"),
              os.path.join(trace_dir, "driver.jsonl")):
        if not os.path.exists(p):
            continue
        recs = []
        with open(p, encoding="utf-8", errors="replace") as f:
            for ln in f:
                try:
                    o = json.loads(ln)
                except (json.JSONDecodeError, ValueError):
                    continue
                t = o.get("mean_tpot_ms")
                if isinstance(t, (int, float)) and t > 1.0:
                    recs.append(o)
        if recs:
            o = recs[-1]
            return {
                "mean_tpot_ms": float(o.get("mean_tpot_ms")),
                "median_tpot_ms": float(o.get("median_tpot_ms") or 0),
                "p95_tpot_ms": float(o.get("p95_tpot_ms") or 0),
                "mean_ttft_ms": float(o.get("mean_ttft_ms") or 0),
                "accept_length": o.get("accept_length"),
                "completed": o.get("completed"),
                "concurrency": float(o.get("concurrency") or 0),
                "duration": float(o.get("duration") or 0),
                "output_throughput": float(o.get("output_throughput") or 0),
            }
    return None


def step_intervals(trace_dir, bs):
    """kernel 时间轴上 DRAFT→DRAFT 间隔 = 一个完整 decode step 墙钟 (ms)。

    只看相邻两个 DRAFT 都是 --bs 的间隔, 排除爬坡跨界 (如 bs7→bs8)。
    投机解码每 step 产出 1+accept_length 个 token, 故 TPOT ≈ 间隔 / (1+accept)。
    """
    paths = sorted(glob.glob(os.path.join(trace_dir, "*.trace.json.gz")))
    if not paths:
        return []
    _, steps, kernels = extract_steps(paths[0])
    off = clock_offset(steps, kernels)
    starts = [(s["ts"] + off, s["bs"]) for s in steps if s["phase"] == "DRAFT"]
    iv = []
    for i in range(len(starts) - 1):
        ts0, bs0 = starts[i]
        ts1, bs1 = starts[i + 1]
        if bs0 == bs and bs1 == bs:
            iv.append((ts1 - ts0) / 1000.0)
    return iv


def tpot_estimate(node, trace_dir, bs):
    """组装 TPOT 对比: 客户端实测 + prof 反推 + 可信度。"""
    client = read_client_tpot(trace_dir)
    iv = step_intervals(trace_dir, bs)
    accept = client.get("accept_length") if client else None
    tokens_per_step = (1 + float(accept)) if accept is not None else None
    prof_ms = (statistics.mean(iv) / tokens_per_step) if iv and tokens_per_step else None
    diff_pct = None
    if prof_ms is not None and client and client["mean_tpot_ms"]:
        diff_pct = (prof_ms - client["mean_tpot_ms"]) / client["mean_tpot_ms"] * 100
    if not iv:
        verdict = "无可用 bs8 step 间隔"
    elif len(iv) < 5:
        verdict = "样本不足/爬坡期, 反推不可信"
    elif diff_pct is not None and abs(diff_pct) > 25:
        verdict = "与客户端偏差过大, 反推不可信"
    else:
        verdict = "稳态 bs8, 反推可信"
    return {
        "client": client, "intervals_ms": iv,
        "tokens_per_step": tokens_per_step,
        "prof_tpot_ms": prof_ms, "diff_pct": diff_pct,
        "verdict": verdict,
        "n_interval": len(iv),
    }


def make_node(trace_dir, label, bs, rank_label="TP"):
    rows, ranks, info = analyze(trace_dir, bs)
    tally, total_penalty, n_step = summarize(rows, ranks)
    return {
        "label": label, "rows": rows, "ranks": ranks, "info": info,
        "tally": tally, "total_penalty": total_penalty, "n_step": n_step,
        "n_ann": len(rows), "rank_label": rank_label,
        "_trace_dir": trace_dir,
        "tpot": tpot_estimate({"label": label}, trace_dir, bs),
    }


def write_outputs(node, out_dir, bs):
    rows, ranks, label = node["rows"], node["ranks"], node["label"]
    tally, total_penalty, n_step = node["tally"], node["total_penalty"], node["n_step"]
    n = len(rows)
    os.makedirs(out_dir, exist_ok=True)

    # ---- CSV: 每 step 每 rank 一行 ----
    csv_path = os.path.join(out_dir, "straggler_steps.csv")
    fields = ["step", "phase", "bs", "rank", "step_ms", "comp_ms", "comm_ms", "wait_ms",
              "dispatch_off_ms", "dispatch_ms", "combine_ms", "n_dispatch", "n_combine",
              "straggler", "penalty_ms"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, rec in enumerate(rows):
            for r in ranks:
                d = rec["ranks"][r]
                w.writerow({
                    "step": i, "phase": rec["phase"], "bs": bs, "rank": f"TP{r}",
                    "step_ms": f"{d['step_dur_us']/1000:.3f}",
                    "comp_ms": f"{d['comp_ms']:.3f}",
                    "comm_ms": f"{d['comm_ms']:.3f}",
                    "wait_ms": f"{d['wait_ms']:.3f}",
                    "dispatch_off_ms": f"{d['dispatch_off_ms']:.3f}",
                    "dispatch_ms": f"{d['dispatch_ms']:.3f}",
                    "combine_ms": f"{d['combine_ms']:.3f}",
                    "n_dispatch": d["n_dispatch"], "n_combine": d["n_combine"],
                    "straggler": 1 if r == rec["straggler"] else 0,
                    "penalty_ms": f"{rec['penalty_ms']:.3f}",
                })

    top = sorted(ranks, key=lambda r: (-tally[r]["count"], -tally[r]["penalty"]))
    win = top[0]
    share = tally[win]["penalty"] / total_penalty * 100 if total_penalty else 0
    info = node["info"]
    phase_str = " / ".join(f"{k} {v}" for k, v in sorted(
        Counter(r["phase"] for r in rows).items()))

    md = [f"# 跨 rank 拖累分析: {label}", "",
          f"> 口径: `--num-steps 10` = 10 个 decode step, 每个 step 写 DRAFT + VERIFY 两条 "
          f"annotation。本节点 trace 每 rank 共 {info['total_ann_per_rank']} 条 annotation "
          f"(8 rank 合计 phase: {info['phase_all']}), 仅保留 bs={bs} 的 {n} 条 = {n_step} 个完整 "
          f"decode step ({phase_str}); 8 rank 合计 bs 分布 {info['bs_all']}, 其中 "
          f"{info['excluded']} 组因 bs≠{bs} 已排除。", ""]
    md += ["## 1. 结论", "",
           f"- **主要拖累 rank: TP{win}** — {tally[win]['count']}/{n} 条 annotation "
           f"(≈{n_step} 个 step) 被判定为最慢, 累计拖累 {tally[win]['penalty']:.1f} ms "
           f"(占全部同步代价 {share:.0f}%)。",
           f"- 显著拖累 (>2% 高于中位) 的 annotation: "
           f"{sum(1 for r in rows if r['is_significant'])}/{n}。",
           "- 判定依据: step 墙钟时长最长者。EP 集合通信(dispatch/combine)必须等齐所有 rank, "
           "最慢者决定整批 step 时间; 其余 rank 是被拖累方。",
           "- 辅助证据: 本地计算 comp_top 与首个 dispatch 到达 off_top 列在逐 step 表中, "
           "但老抓包的 CPU/GPU 时钟域漂移会让它们失真, 不参与判定。", ""]
    md += ["## 2. 各 rank 汇总", "",
           "| rank | 最慢次数 | 累计代价(ms) | 平均 step(ms) | 平均 comp(ms) | 平均 dispatch 偏移(ms) |",
           "|---:|---:|---:|---:|---:|---:|"]
    for r in top:
        t = tally[r]
        md.append(f"| TP{r} | {t['count']} | {t['penalty']:.1f} | "
                  f"{statistics.mean(t['step_ms']):.2f} | {statistics.mean(t['comp_ms']):.2f} | "
                  f"{statistics.mean(t['off_ms']):.2f} |")
    md += ["", "## 3. 逐 annotation 归因", "",
           "| # | phase | 最慢 rank | comp_top | off_top | 同步代价(ms) | 中位 step(ms) |",
           "|---:|---|---|---|---|---:|---:|"]
    for i, rec in enumerate(rows):
        ev = rec["evidence"]
        md.append(f"| {i} | {rec['phase']} | TP{rec['straggler']} | "
                  f"TP{ev['comp_top']} | TP{ev['off_top']} | "
                  f"{rec['penalty_ms']:.2f} | {rec['median_step_ms']:.2f} |")
    md += ["", "## 4. TPOT 推导 (客户端实测 vs prof 反推)", ""]
    tp = node.get("tpot") or {}
    c = tp.get("client")
    if c:
        md += ["| 指标 | 值 |", "|---|---:|",
               f"| 客户端 mean TPOT | {c['mean_tpot_ms']:.2f} ms |",
               f"| 客户端 median TPOT | {c['median_tpot_ms']:.2f} ms |",
               f"| 客户端 p95 TPOT | {c['p95_tpot_ms']:.2f} ms |",
               f"| 客户端 TTFT | {c['mean_ttft_ms']:.2f} ms |",
               f"| accept_length | {c['accept_length']} |",
               f"| 每 step 产出 token | {tp.get('tokens_per_step')} |",
               f"| prof 反推 step 墙钟 | {statistics.mean(tp['intervals_ms']):.2f} ms "
               f"({tp['n_interval']} 个 bs{bs} 间隔) |",
               f"| prof 反推 TPOT | {tp['prof_tpot_ms']:.2f} ms |",
               f"| 与客户端差异 | {tp['diff_pct']:+.1f}% |",
               f"| 可信度 | {tp['verdict']} |", ""]
    else:
        md += ["> 未找到 perf_pass/driver.jsonl 或 driver.jsonl, 无法读客户端 TPOT。", ""]
    md += ["> 口径: 投机解码 accept_length=4 时每 step 产出 1+4=5 个 token, "
           "prof 反推 TPOT = 相邻 DRAFT 的 kernel 时间轴间隔 ÷ 5。"
           "样本不足或刚爬坡完成时反推会偏低, 以客户端实测为准。", ""]
    md += ["## 5. 注意", "",
           "- `comp_ms` 含非通信 kernel; `wait_ms` = step_dur − comp − comm, 反映调度/同步空档。",
           "- 若某 rank 的 dispatch 偏移明显更大, 说明它本地计算结束得晚, 是真正的源头;",
           "  若只是 step_dur 大而 comp 正常, 更可能是它在等其他 rank (受害者)。", ""]
    md_path = os.path.join(out_dir, "prof_straggler.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    # ---- HTML: 与 prof_compare 同配色 ----
    rows_html = "".join(
        f'<tr><td>TP{r}</td><td>{tally[r]["count"]}</td><td>{tally[r]["penalty"]:.1f}</td>'
        f'<td>{statistics.mean(tally[r]["step_ms"]):.2f}</td>'
        f'<td>{statistics.mean(tally[r]["comp_ms"]):.2f}</td>'
        f'<td>{statistics.mean(tally[r]["off_ms"]):.2f}</td></tr>'
        for r in top)
    step_html = "".join(
        f'<tr><td>{i}</td><td>{rec["phase"]}</td><td>TP{rec["straggler"]}</td>'
        f'<td>TP{rec["evidence"]["comp_top"]}</td><td>TP{rec["evidence"]["off_top"]}</td>'
        f'<td>{rec["penalty_ms"]:.2f}</td></tr>'
        for i, rec in enumerate(rows))
    title = html.escape(f"跨 rank 拖累分析 · {label} · bs={bs}")
    doc = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>{title}</title>
<style>
:root{{--bg:#f4f6f9;--surface:#fff;--fg:#111827;--muted:#6b7280;--line:#e5e9f0;--accent:#4f46e5;--bad:#e11d48;--ok:#059669;--warn:#d97706;--warn-bg:#fffbeb;--warn-line:#fde68a}}
*{{box-sizing:border-box}}
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;padding:30px 32px 48px;background:linear-gradient(180deg,#fafbfc 0,var(--bg) 320px);color:var(--fg);font-size:13px;line-height:1.5}}
h1{{font-size:23px;font-weight:680;letter-spacing:-.02em;margin:0 0 6px;display:flex;align-items:center;gap:11px}}
h1::before{{content:"";width:5px;height:23px;border-radius:3px;background:linear-gradient(180deg,#818cf8,var(--accent));flex:none}}
h2{{font-size:12px;font-weight:650;letter-spacing:.09em;text-transform:uppercase;color:#94a3b8;margin:28px 0 10px}}
.sub{{color:var(--muted);margin:0 0 22px;font-size:12px}}
.card{{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px 20px;margin-bottom:12px;box-shadow:0 1px 2px rgba(16,24,40,.04),0 2px 8px rgba(16,24,40,.03)}}
.card.warn{{background:var(--warn-bg);border-color:var(--warn-line);border-left:4px solid var(--warn)}}
.card b{{color:var(--bad)}}
table{{border-collapse:separate;border-spacing:0;width:100%;background:var(--surface);font-size:12px;border:1px solid var(--line);border-radius:12px;overflow:hidden;box-shadow:0 1px 2px rgba(16,24,40,.03)}}
th,td{{border-bottom:1px solid var(--line);padding:9px 12px;text-align:left}}
th{{background:#f8fafc;font-weight:650;font-size:11px;letter-spacing:.03em;color:#475569}}
td.num{{text-align:right;font-variant-numeric:tabular-nums}}
tbody tr:last-child td{{border-bottom:none}} tbody tr:hover td{{background:#fafbfc}}
</style></head><body>
<h1>{title}</h1>
<div class="sub">仅比较 bs={bs} · {n} 条 annotation = {n_step} 个 decode step (DRAFT+VERIFY) · 跨 rank 按 index 对齐</div>
<div class="card warn"><b>主要拖累 rank: TP{win}</b> — {tally[win]['count']}/{n} 条 annotation 被判为最慢,
累计拖累 {tally[win]['penalty']:.1f} ms, 占全部同步代价 {share:.0f}%。
<p>EP 集合通信必须等齐所有 rank, 最慢者决定整批 step 时间, 其余 rank 是被拖累方。
判定依据: step 墙钟时长最长者; comp_top / off_top 为辅助证据, 老抓包时钟域漂移时不参与判定。</p></div>
<h2>各 rank 汇总</h2>
<table><thead><tr><th>rank</th><th>最慢次数</th><th>累计代价(ms)</th><th>平均 step(ms)</th><th>平均 comp(ms)</th><th>平均 dispatch 偏移(ms)</th></tr></thead><tbody>{rows_html}</tbody></table>
<h2>逐 annotation 归因</h2>
<table><thead><tr><th>#</th><th>phase</th><th>最慢 rank</th><th>comp_top</th><th>off_top</th><th>同步代价(ms)</th></tr></thead><tbody>{step_html}</tbody></table>
</body></html>"""
    html_path = os.path.join(out_dir, "prof_straggler.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return md_path, csv_path, html_path


CSS = """<style>
:root{--bg:#f4f6f9;--surface:#fff;--fg:#111827;--muted:#6b7280;--line:#e5e9f0;--accent:#4f46e5;--ok:#059669;--ok-bg:#ecfdf5;--ok-line:#a7f3d0;--bad:#e11d48;--bad-bg:#fff1f2;--bad-line:#fecdd3;--warn:#d97706;--warn-bg:#fffbeb;--warn-line:#fde68a}
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;padding:30px 32px 48px;background:linear-gradient(180deg,#fafbfc 0,var(--bg) 320px);color:var(--fg);font-size:13px;line-height:1.5}
h1{font-size:23px;font-weight:680;letter-spacing:-.02em;margin:0 0 6px;display:flex;align-items:center;gap:11px}
h1::before{content:"";width:5px;height:23px;border-radius:3px;background:linear-gradient(180deg,#818cf8,var(--accent));flex:none}
h2{font-size:12px;font-weight:650;letter-spacing:.09em;text-transform:uppercase;color:#94a3b8;margin:28px 0 10px}
.sub{color:var(--muted);margin:0 0 22px;font-size:12px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px 20px;margin-bottom:12px;box-shadow:0 1px 2px rgba(16,24,40,.04),0 2px 8px rgba(16,24,40,.03)}
.card.ok{background:var(--ok-bg);border-color:var(--ok-line);border-left:4px solid var(--ok)}
.card.bad{background:var(--bad-bg);border-color:var(--bad-line);border-left:4px solid var(--bad)}
.card.warn{background:var(--warn-bg);border-color:var(--warn-line);border-left:4px solid var(--warn)}
.ct{font-weight:650;margin-bottom:6px}.card p{margin:4px 0;color:#4b5563}.card ul{margin:6px 0;padding-left:20px}.card li{margin:3px 0}
.tag{background:var(--bad-bg);color:var(--bad);border:1px solid var(--bad-line);font-size:11px;font-weight:600;padding:1px 7px;border-radius:999px}
.tag-compute{background:#f1f5f9;color:#475569;border:1px solid #e2e8f0;font-size:11px;font-weight:600;padding:1px 7px;border-radius:999px}
.up{color:var(--bad)}.down{color:var(--ok)}
.vs{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:14px 0}
.vs-card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px 18px;box-shadow:0 1px 2px rgba(16,24,40,.04)}
.vs-card.bad{border-top:3px solid var(--bad)}
.vs-name{font-size:12px;font-weight:700;color:#374151;margin-bottom:10px;padding-bottom:8px;border-bottom:1px solid var(--line)}
.kv{display:flex;justify-content:space-between;padding:5px 0;font-size:12px;border-bottom:1px dashed #eef1f5}.kv:last-child{border-bottom:none}
.kv .k{color:var(--muted)}.kv .v{font-weight:650;font-variant-numeric:tabular-nums}
.hl{color:var(--bad);font-weight:700}
table{border-collapse:separate;border-spacing:0;width:100%;background:var(--surface);font-size:12px;border:1px solid var(--line);border-radius:12px;overflow:hidden;box-shadow:0 1px 2px rgba(16,24,40,.03)}
th,td{border-bottom:1px solid var(--line);padding:9px 12px;text-align:left}
th{background:#f8fafc;font-weight:650;font-size:11px;letter-spacing:.03em;color:#475569}
td.num{text-align:right;font-variant-numeric:tabular-nums}
tr.win td{background:var(--bad-bg);font-weight:650}
tbody tr:last-child td{border-bottom:none}tbody tr:hover td{background:#fafbfc}
ul.findings{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:14px 18px 14px 36px;list-style:disc;box-shadow:0 1px 2px rgba(16,24,40,.04)}
ul.findings li{margin:6px 0}.critical{color:var(--bad);font-weight:650}.warn{color:var(--warn);font-weight:600}
</style>"""


def kernel_stats(trace_dir, bs):
    """按真实 step 边界 (相邻 DRAFT 起点) 归一的 kernel 耗时。

    返回 {kernel_name: ms/step/rank}。用 kernel 时间轴 + clock_offset,
    只用两端都 bs==bs 的 step, 避免 annotation dur 只有 2~10ms 而真实 step
    墙钟 40~200ms 导致 kernel 落在 annotation 窗口外的问题。
    """
    paths = sorted(glob.glob(os.path.join(trace_dir, "*.trace.json.gz")))
    if not paths:
        return {}, 0, 0
    per_rank = [extract_steps(p) for p in paths]
    offs = {r: clock_offset(s, k) for r, s, k in per_rank}
    agg = defaultdict(float)
    nstep_rank = 0
    for rank, steps, kernels in per_rank:
        off = offs[rank]
        drafts = [(s["ts"] + off, s["bs"]) for s in steps if s["phase"] == "DRAFT"]
        for i in range(len(drafts) - 1):
            (t0, bs0), (t1, bs1) = drafts[i], drafts[i + 1]
            if bs0 != bs or bs1 != bs:
                continue
            nstep_rank += 1
            for ts, dur, name in kernels:
                if t0 <= ts < t1:
                    agg[name] += dur / 1000.0
    if not nstep_rank:
        return {}, 0, len(per_rank)
    return {k: v / nstep_rank for k, v in agg.items()}, nstep_rank, len(per_rank)


def short_kernel(name, maxlen=58):
    """把超长模板 kernel 名压成可读短名。"""
    s = name.strip()
    for marker in ("::internode_ll::", "::decode::", "::"):
        if marker in s:
            head = s.split(marker, 1)
            tail = head[1].split("<", 1)[0].split("(", 1)[0]
            return (head[0].split("::")[-1] + "::" + tail)[:maxlen]
    m = re.match(r"^(Cijk_\w+)", s)
    if m:
        return m.group(1)[:maxlen]
    base = s.split("<", 1)[0].split("(", 1)[0]
    return (base or s)[:maxlen]


def _mean_or_na(vals):
    return f"{statistics.mean(vals):.2f}" if vals else "n/a"


def tpot_card(node, tp):
    c = tp.get("client") or {}
    verdict = tp.get("verdict", "n/a")
    vcls = "hl" if "不可信" in verdict else ""
    rows = [
        ("客户端 mean TPOT", f"{c.get('mean_tpot_ms', 0):.2f} ms" if c else "n/a"),
        ("客户端 median TPOT", f"{c.get('median_tpot_ms', 0):.2f} ms" if c else "n/a"),
        ("客户端 p95 TPOT", f"{c.get('p95_tpot_ms', 0):.2f} ms" if c else "n/a"),
        ("客户端 TTFT", f"{c.get('mean_ttft_ms', 0):.2f} ms" if c else "n/a"),
        ("output 吞吐", f"{c.get('output_throughput', 0):.0f} tok/s" if c else "n/a"),
        ("accept_length", str(c.get("accept_length", "n/a"))),
        ("每 step 产出 token", str(tp.get("tokens_per_step") or "n/a")),
        ("prof step 墙钟", f"{_mean_or_na(tp.get('intervals_ms'))} ms "
                          f"({tp.get('n_interval', 0)} 间隔)"),
        ("prof 反推 TPOT", f"{tp['prof_tpot_ms']:.2f} ms" if tp.get("prof_tpot_ms") else "n/a"),
        ("与客户端差异", f"{tp['diff_pct']:+.1f}%" if tp.get("diff_pct") is not None else "n/a"),
        ("反推可信度", f'<span class="{vcls}">{html.escape(verdict)}</span>'),
    ]
    kvs = "".join(f'<div class="kv"><span class="k">{k}</span><span class="v">{v}</span></div>'
                  for k, v in rows)
    return (f'<div class="vs-card"><div class="vs-name">{html.escape(node["label"])} · TPOT</div>'
            f'{kvs}</div>')


def write_compare(a, b, out_dir, bs):
    """双节点 straggler 对比: a=基线, b=目标。只比 bs=8。"""
    os.makedirs(out_dir, exist_ok=True)
    la, lb = a["label"], b["label"]

    def top_rank(node):
        return sorted(node["ranks"], key=lambda r: (-node["tally"][r]["count"],
                                                    -node["tally"][r]["penalty"]))[0]

    wa, wb = top_rank(a), top_rank(b)
    ta, tb = a["tally"][wa], b["tally"][wb]
    sha = ta["penalty"] / a["total_penalty"] * 100 if a["total_penalty"] else 0
    shb = tb["penalty"] / b["total_penalty"] * 100 if b["total_penalty"] else 0

    md = [f"# 跨节点 Straggler 对比: {la} vs {lb} · bs={bs}", "",
          "> 口径: 两个节点各自独立抓 prof; 只比较所有 rank 的 bs 都=8 的完整 decode step。",
          f"> `--num-steps 10` = 10 个 decode step, 每 step 写 DRAFT+VERIFY 两条 annotation; "
          f"报告里的条数=annotation, step 数=annotation/2。", ""]

    # Kernel 级差异前置
    ka, ka_n, ka_r = kernel_stats(a.get("_trace_dir", ""), bs)
    kb, kb_n, kb_r = kernel_stats(b.get("_trace_dir", ""), bs)
    all_k = set(ka) | set(kb)
    md += ["## 1. Kernel 级差异 (ms/step/rank, 按绝对差排序)", "",
           "| kernel | 类别 | " + la + " | " + lb + " | Δ (a-b) | Δ% |",
           "|---|---|---:|---:|---:|---:|"]
    for name in sorted(all_k, key=lambda n: -(abs(ka.get(n, 0) - kb.get(n, 0))))[:12]:
        va, vb = ka.get(name, 0.0), kb.get(name, 0.0)
        delta = va - vb
        pct = (delta / vb * 100) if vb else (100.0 if va else 0.0)
        cat = "comm" if is_comm(name) else "compute"
        md.append(f"| {short_kernel(name)} | {cat} | {va:.2f} | {vb:.2f} | "
                  f"{delta:+.2f} | {pct:+.0f}% |")
    md += ["", "> 用相邻 DRAFT 起点的 kernel 时间轴间隔作为真实 step 边界 (annotation dur 只有 "
           "2~10ms, 远小于实际 step 墙钟)。样本: " + la + f" {ka_n} / " + lb + f" {kb_n} step-rank。",
           "- `comm` = dispatch/combine/notify 集合通信; `compute` = 计算 kernel。", ""]

    md += ["## 2. 结论 (谁拖累谁)", "",
           f"- **{la}**: TP{wa} 拖累其余 7 个 rank — {ta['count']}/{a['n_ann']} 条 annotation "
           f"(≈{a['n_step']} 个 decode step) 最慢, 累计同步代价 {ta['penalty']:.1f} ms "
           f"(占本节点 {sha:.0f}%)。",
           f"- **{lb}**: TP{wb} 拖累其余 7 个 rank — {tb['count']}/{b['n_ann']} 条 annotation "
           f"(≈{b['n_step']} 个 decode step) 最慢, 累计同步代价 {tb['penalty']:.1f} ms "
           f"(占本节点 {shb:.0f}%)。",
           "- 这是**节点内部**的 rank 拖累, 不是两个节点之间互相拖累: 两次 prof 是分开抓的, "
           "每次都是 8 个 rank 里某一个最慢, 把其他 7 个卡在 EP 同步点。",
           f"- 拖累的 rank 不同 ({la} 是 TP{wa}, {lb} 是 TP{wb}), 说明是节点内局部热点 "
           "(expert 负载 / NUMA 绑定 / 主频差异), 不是两节点共性问题。",
           f"- 可比样本不等: {la} 全程 bs8 ({a['n_step']} 个 step), "
           f"{lb} 前 6 个 step 在 bs0→1→2→5→7 爬坡被排除, 只剩 {b['n_step']} 个 step。",
           "- 因此**不能直接拿两节点的总耗时对比归因于节点**, 必须先看各自内部的 straggler。", ""]
    md += ["## 3. 节点并排对比", "",
           "| 指标 | " + la + " | " + lb + " |", "|---|---:|---:|",
           f"| 主要拖累 rank | TP{wa} | TP{wb} |",
           f"| 最慢占比 | {ta['count']}/{a['n_ann']} ({ta['count']/a['n_ann']*100:.0f}%) | "
           f"{tb['count']}/{b['n_ann']} ({tb['count']/b['n_ann']*100:.0f}%) |",
           f"| 累计同步代价 (ms) | {ta['penalty']:.1f} | {tb['penalty']:.1f} |",
           f"| 平均每 annotation 同步代价 (ms) | {ta['penalty']/a['n_ann']:.2f} | "
           f"{tb['penalty']/b['n_ann']:.2f} |",
           f"| 可比 decode step 数 | {a['n_step']} | {b['n_step']} |",
           f"| 每 rank annotation 总数 | {a['info']['total_ann_per_rank']} | "
           f"{b['info']['total_ann_per_rank']} |",
           f"| 爬坡排除组数 | {a['info']['excluded']} | {b['info']['excluded']} |", ""]
    md += ["## 4. 逐 rank 对齐", "",
           "| rank | " + la + " 最慢次数 | " + la + " 累计(ms) | " + lb + " 最慢次数 | "
           + lb + " 累计(ms) |", "|---:|---:|---:|---:|---:|"]
    for r in sorted(set(a["ranks"]) | set(b["ranks"])):
        ra = a["tally"].get(r, {}).get("count", "-")
        pa = a["tally"].get(r, {}).get("penalty", 0)
        rb = b["tally"].get(r, {}).get("count", "-")
        pb = b["tally"].get(r, {}).get("penalty", 0)
        md.append(f"| TP{r} | {ra} | {pa:.1f} | {rb} | {pb:.1f} |")

    # TPOT: 客户端实测 + prof 反推
    ta_, tb_ = a.get("tpot") or {}, b.get("tpot") or {}
    ca, cb = ta_.get("client"), tb_.get("client")
    md += ["", "## 5. TPOT 对比 (客户端实测 vs prof 反推)", "",
           "| 指标 | " + la + " | " + lb + " |", "|---|---:|---:|"]
    def tv(tp, key, fmt="{:.2f}"):
        if not tp or tp.get(key) is None:
            return "n/a"
        return fmt.format(tp[key])
    md += [
        f"| 客户端 mean TPOT (ms) | {tv(ca, 'mean_tpot_ms')} | {tv(cb, 'mean_tpot_ms')} |",
        f"| 客户端 median TPOT (ms) | {tv(ca, 'median_tpot_ms')} | {tv(cb, 'median_tpot_ms')} |",
        f"| 客户端 p95 TPOT (ms) | {tv(ca, 'p95_tpot_ms')} | {tv(cb, 'p95_tpot_ms')} |",
        f"| 客户端 TTFT (ms) | {tv(ca, 'mean_ttft_ms')} | {tv(cb, 'mean_ttft_ms')} |",
        f"| 客户端 output 吞吐 (tok/s) | {tv(ca, 'output_throughput', '{:.0f}')} | "
        f"{tv(cb, 'output_throughput', '{:.0f}')} |",
        f"| accept_length | {tv(ca, 'accept_length', '{}')} | {tv(cb, 'accept_length', '{}')} |",
        f"| 每 step 产出 token | {tv(ta_, 'tokens_per_step', '{}')} | "
        f"{tv(tb_, 'tokens_per_step', '{}')} |",
        f"| prof 反推 step 墙钟 (ms) | {_mean_or_na(ta_.get('intervals_ms'))} | "
        f"{_mean_or_na(tb_.get('intervals_ms'))} |",
        f"| prof 反推 TPOT (ms) | {tv(ta_, 'prof_tpot_ms')} | {tv(tb_, 'prof_tpot_ms')} |",
        f"| 与客户端差异 | {tv(ta_, 'diff_pct', '{:+.1f}%')} | {tv(tb_, 'diff_pct', '{:+.1f}%')} |",
        f"| 反推可信度 | {ta_.get('verdict', 'n/a')} | {tb_.get('verdict', 'n/a')} |", ""]
    if ca and cb:
        md += [f"- 客户端实测: {la} TPOT **{ca['mean_tpot_ms']:.2f} ms** vs "
               f"{lb} **{cb['mean_tpot_ms']:.2f} ms** "
               f"({lb} 快 {(1-cb['mean_tpot_ms']/ca['mean_tpot_ms'])*100:.0f}%)。",
               "- prof 反推 = 相邻 DRAFT 的 kernel 时间轴间隔 ÷ (1+accept_length); "
               "样本不足或刚爬坡完成时会偏低, 以客户端实测为准。", ""]
    md += ["## 6. 口径说明", "",
           "- `--num-steps N` 是服务端 `/start_profile` 的 decode step 数, "
           "投机解码每个 step 写 DRAFT + VERIFY 两条 annotation。",
           f"- {la} trace 每 rank {a['info']['total_ann_per_rank']} 条 annotation "
           f"(8 rank 合计 phase: {a['info']['phase_all']}, bs: {a['info']['bs_all']})。",
           f"- {lb} trace 每 rank {b['info']['total_ann_per_rank']} 条 annotation "
           f"(8 rank 合计 phase: {b['info']['phase_all']}, bs: {b['info']['bs_all']})。",
           "- 判定依据: step 墙钟时长最长者; comp_top / off_top 仅作辅助证据, "
           "老抓包 CPU/GPU 时钟域漂移时不参与判定。", ""]
    md_path = os.path.join(out_dir, "prof_straggler_compare.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    def vs_card(node, win):
        t = node["tally"][win]
        share = t["penalty"] / node["total_penalty"] * 100 if node["total_penalty"] else 0
        rows = [
            ("主要拖累 rank", f'<span class="hl">TP{win}</span>'),
            ("最慢占比", f"{t['count']}/{node['n_ann']} ({t['count']/node['n_ann']*100:.0f}%)"),
            ("累计同步代价", f"{t['penalty']:.1f} ms ({share:.0f}%)"),
            ("平均每 annotation 代价", f"{t['penalty']/node['n_ann']:.2f} ms"),
            ("可比 decode step", f"{node['n_step']} 个"),
            ("爬坡排除", f"{node['info']['excluded']} 组"),
        ]
        kvs = "".join(f'<div class="kv"><span class="k">{k}</span><span class="v">{v}</span></div>'
                      for k, v in rows)
        return (f'<div class="vs-card bad"><div class="vs-name">{html.escape(node["label"])}</div>'
                f'{kvs}</div>')

    rank_rows = []
    for r in sorted(set(a["ranks"]) | set(b["ranks"])):
        ra = a["tally"].get(r, {})
        rb = b["tally"].get(r, {})
        cls = ' class="win"' if r in (wa, wb) else ""
        rank_rows.append(
            f'<tr{cls}><td>TP{r}</td><td class="num">{ra.get("count", "-")}</td>'
            f'<td class="num">{ra.get("penalty", 0):.1f}</td>'
            f'<td class="num">{rb.get("count", "-")}</td>'
            f'<td class="num">{rb.get("penalty", 0):.1f}</td></tr>')
    findings = [
        f'<li><span class="critical">{la} 是 TP{wa} 拖累其余 7 个 rank</span> '
        f'({ta["count"]}/{a["n_ann"]} 条 annotation 最慢, 累计 {ta["penalty"]:.1f} ms)。</li>',
        f'<li><span class="critical">{lb} 是 TP{wb} 拖累其余 7 个 rank</span> '
        f'({tb["count"]}/{b["n_ann"]} 条 annotation 最慢, 累计 {tb["penalty"]:.1f} ms)。</li>',
        '<li class="warn">这是节点内部的 rank 拖累, 不是 nmz106 和 nmz9 之间互相拖累 —— '
        '两次 prof 分开抓, 每次都是 8 个 rank 里某一个最慢, 把其余 rank 卡在 EP 同步点。</li>',
        f'<li>拖累 rank 不同 (TP{wa} vs TP{wb}), 更像是节点内局部热点 '
        '(expert 负载 / NUMA 绑定 / 主频差异), 不是共性。</li>',
        f'<li class="warn">可比样本不等: {la} 全程 bs8 ({a["n_step"]} step), '
        f'{lb} 前 6 个 step 在 bs0→1→2→5→7 爬坡, 只有 {b["n_step"]} 个 step 可比。'
        '不能直接拿两节点总耗时归因于节点。</li>',
    ]
    note = (f"--num-steps 10 = 10 个 decode step, 每 step 写 DRAFT + VERIFY 两条 annotation。"
            f"{la} 每 rank {a['info']['total_ann_per_rank']} 条 (8 rank 合计 phase "
            f"{a['info']['phase_all']}, bs {a['info']['bs_all']}); "
            f"{lb} 每 rank {b['info']['total_ann_per_rank']} 条 (8 rank 合计 phase "
            f"{b['info']['phase_all']}, bs {b['info']['bs_all']})。")

    # ---- Kernel 级差异 (放最前面) ----
    ka, ka_n, ka_r = kernel_stats(a.get("_trace_dir", ""), bs)
    kb, kb_n, kb_r = kernel_stats(b.get("_trace_dir", ""), bs)
    all_kernels = set(ka) | set(kb)
    kernel_rows = []
    for name in sorted(all_kernels, key=lambda n: -(abs(ka.get(n, 0) - kb.get(n, 0))))[:12]:
        va, vb = ka.get(name, 0.0), kb.get(name, 0.0)
        delta = va - vb
        pct = (delta / vb * 100) if vb else (100.0 if va else 0.0)
        cls = "up" if delta > 0 else "down"
        cat = "comm" if is_comm(name) else "compute"
        cat_cls = "tag" if cat == "comm" else "tag-compute"
        kernel_rows.append(
            f'<tr><td title="{html.escape(name)}">{html.escape(short_kernel(name))}</td>'
            f'<td><span class="{cat_cls}">{cat}</span></td>'
            f'<td class="num">{va:.2f}</td><td class="num">{vb:.2f}</td>'
            f'<td class="num {cls}">{delta:+.2f}</td><td class="num {cls}">{pct:+.0f}%</td></tr>')
    ka_total, kb_total = sum(ka.values()), sum(kb.values())
    kernel_summary = ""
    if ka and kb:
        top_delta = sorted(all_kernels, key=lambda n: -(ka.get(n, 0) - kb.get(n, 0)))[:3]
        items = "、".join(f"{short_kernel(n)} ({ka.get(n,0)-kb.get(n,0):+.1f} ms)" for n in top_delta)
        kernel_summary = (f'<div class="card bad"><div class="ct">Kernel 瓶颈定位</div>'
            f'<p>按真实 step 边界归一 (ms/step/rank), 只取 bs={bs} 的稳定 step。'
            f'两节点最大差异 kernel: <span class="hl">{items}</span>。</p>'
            f'<p>{la} kernel 总计 {ka_total:.1f} ms/step/rank, {lb} {kb_total:.1f}; '
            f'样本 {ka_n} / {kb_n} step-rank。</p></div>')

    title = html.escape(f"跨节点 Straggler 对比 · {la} vs {lb} · bs={bs}")
    doc = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>{title}</title>
{CSS}</head><body>
<h1>{title}</h1>
<div class="sub">两个节点各自独立抓 prof · 只比较 bs={bs} 的完整 decode step · 每条=annotation, step 数=annotation/2</div>
<h2>Kernel 级差异 (ms/step/rank · 按绝对差排序)</h2>
{kernel_summary}
<table><thead><tr><th>kernel (简称)</th><th>类别</th><th>{html.escape(la)}</th><th>{html.escape(lb)}</th>
<th>Δ (a-b)</th><th>Δ%</th></tr></thead>
<tbody>{''.join(kernel_rows)}</tbody></table>
<div class="card warn" style="margin-top:12px"><div class="ct">Kernel 口径</div>
<p>用相邻 DRAFT 起点的 kernel 时间轴间隔作为真实 step 边界 (annotation 的 dur 只有 2~10ms,
远小于实际 step 墙钟, 不能用它切窗口)。`comm` = dispatch/combine/notify 集合通信,
`compute` = 计算 kernel。红=基线更慢, 绿=目标更慢。</p></div>
<h2>结论: 谁拖累谁</h2>
<div class="card bad"><div class="ct">结论: 谁拖累谁</div>
<p><span class="hl">{la}: TP{wa}</span> 拖累其余 7 个 rank; <span class="hl">{lb}: TP{wb}</span> 拖累其余 7 个 rank。</p>
<p>这是<b>节点内部</b>的 rank 拖累, 不是两个节点之间互相拖累。每次 prof 都是 8 个 rank 里某一个最慢,
把其余 rank 卡在 EP 集合通信同步点。拖累 rank 不同, 说明更像节点内局部热点而非共性问题。</p></div>
<h2>节点并排</h2>
<div class="vs">{vs_card(a, wa)}{vs_card(b, wb)}</div>
<h2>关键结论</h2>
<ul class="findings">{''.join(findings)}</ul>
<h2>逐 rank 对齐 (最慢次数 / 累计代价 ms)</h2>
<table><thead><tr><th>rank</th><th>{html.escape(la)} 最慢</th><th>{html.escape(la)} 代价</th>
<th>{html.escape(lb)} 最慢</th><th>{html.escape(lb)} 代价</th></tr></thead>
<tbody>{''.join(rank_rows)}</tbody></table>
<h2>TPOT: 客户端实测 vs prof 反推</h2>
<div class="vs">{tpot_card(a, ta_)}{tpot_card(b, tb_)}</div>
<div class="card warn"><div class="ct">TPOT 口径</div>
<p>客户端 TPOT 来自 perf_pass/driver.jsonl (正常负载那条), 是整段负载的 per-token 平均;
prof 反推 = 相邻 DRAFT 的 kernel 时间轴间隔 ÷ (1+accept_length)。
投机解码 accept_length=4 时每 step 产出 5 个 token。样本不足或刚爬坡完成会让反推偏低,
以客户端实测为准。</p></div>
<div class="card warn" style="margin-top:14px"><div class="ct">口径说明</div><p>{html.escape(note)}</p>
<p>判定依据: step 墙钟时长最长者; comp_top / off_top 仅作辅助证据, 老抓包 CPU/GPU 时钟域漂移时不参与判定。</p></div>
</body></html>"""
    html_path = os.path.join(out_dir, "prof_straggler_compare.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return md_path, html_path


def main():
    ap = argparse.ArgumentParser(description="跨 rank 对齐 profiler trace, 识别拖累 rank")
    ap.add_argument("trace_dir", help="含 *.trace.json.gz 的目录 (基线)")
    ap.add_argument("--bs", type=int, default=8, help="只比较该 bs 的完整 step (默认 8)")
    ap.add_argument("--out", default=None, help="输出目录, 默认 trace_dir")
    ap.add_argument("--label", default=None, help="报告标题中的标签 (基线)")
    ap.add_argument("--compare-with", default=None,
                    help="另一个 trace 目录, 传入后生成双节点对比报告")
    ap.add_argument("--compare-label", default=None, help="对比目录的标签 (目标)")
    args = ap.parse_args()

    label = args.label or os.path.basename(os.path.normpath(args.trace_dir))
    node = make_node(args.trace_dir, label, args.bs)

    if args.compare_with:
        lb_label = args.compare_label or os.path.basename(os.path.normpath(args.compare_with))
        print(f"[INFO] 对比节点: {lb_label}")
        node_b = make_node(args.compare_with, lb_label, args.bs)
    else:
        node_b = None

    out = args.out or args.trace_dir
    md, csv_path, html_path = write_outputs(node, out, args.bs)
    print(f"[INFO] 报告: {md}\n[INFO] 数据: {csv_path}\n[INFO] 看板: {html_path}")

    tally = node["tally"]
    top = sorted(tally.items(), key=lambda x: -x[1]["count"])
    print(f"[结论] {label} bs={args.bs} 共 {node['n_ann']} 条 annotation "
          f"({node['n_step']} 个 decode step), 主要拖累 rank: "
          + ", ".join(f"TP{r}({t['count']}次)" for r, t in top[:3]))

    if node_b:
        cmp_md, cmp_html = write_compare(node, node_b, out, args.bs)
        tb = node_b["tally"]
        top_b = sorted(tb.items(), key=lambda x: -x[1]["count"])
        print(f"[结论] {node_b['label']} bs={args.bs} 共 {node_b['n_ann']} 条 annotation "
              f"({node_b['n_step']} 个 decode step), 主要拖累 rank: "
              + ", ".join(f"TP{r}({t['count']}次)" for r, t in top_b[:3]))
        print(f"[INFO] 对比报告: {cmp_md}\n[INFO] 对比看板: {cmp_html}")


if __name__ == "__main__":
    main()
