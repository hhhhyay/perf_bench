#!/usr/bin/env python3
"""对比两次 torch profiler 抓取 (例如不同节点 / 不同版本) 的性能差异。

输入是两个 prof 目录, 每个目录应含 prof_analyze.py 产出的:
    prof_kernels.csv  kernel,count,total_ms,mean_us,share_pct
    prof_ranks.csv    file,span_s,gpu_busy_s,busy_pct,events,parse_s
    prof_sched.csv    gaps/comm/head/tail gap 等
可选:
    prof_params.json  prof_capture.sh 落盘的抓取参数, 用于校验两次是否同口径
    perf_pass/driver.jsonl  客户端 TPOT, 用于 TPOT 对账

所有耗时指标统一归一到 "每 step 每 rank 的毫秒数", 这样两次抓取即使
rank 数或 num_steps 不同也可以直接比较。但**参数不一致时结论不可归因于
节点差异**, 报告会在顶部显著标注。

用法:
    python3 sglang/prof_compare.py <BASE_DIR> <TARGET_DIR> \
        [--label-base nmz106] [--label-target nmz9] \
        [--steps 10] [--top 20] [--out DIR]

输出:
    <out>/prof_compare.md      人类可读差异报告 (含自动结论)
    <out>/prof_compare.csv     kernel 级差异明细
    <out>/prof_compare.html    对比看板 (顶部结论卡片 + 分类差异)
"""

import argparse
import csv
import html
import json
import os
import re
import sys


# 参数一致性校验: (json 键, 展示名, 是否关键)
# 关键参数不一致 -> 报告顶部红色警告, 结论不能直接归因于节点/版本差异。
PARAM_FIELDS = [
    ("mode", "抓取模式", True),
    ("case.in", "输入长度", True),
    ("case.out", "输出长度", True),
    ("case.hit", "命中率", True),
    ("bs", "全局并发", True),
    ("per_dp_bs", "每 DP 并发", True),
    ("dp_size", "DP size", True),
    ("num_steps", "抓取步数", True),
    ("start_step", "起始 step", False),
    ("activities", "profiler activities", False),
    ("fake_prefill", "fake-prefill", True),
    ("num_prompts", "请求数", False),
    ("ranks", "rank 数", True),
    ("model", "模型", True),
]


def read_csv(path):
    if not os.path.exists(path):
        return []
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    except (OSError, csv.Error) as exc:
        print(f"[WARN] 读取 {path} 失败: {exc}", file=sys.stderr)
        return []


def fnum(row, key, default=0.0):
    try:
        value = float(row.get(key, ""))
        return value if value == value and abs(value) != float("inf") else default
    except (TypeError, ValueError):
        return default


def categorize(name):
    """与 prof_dashboard.py 保持一致的分类口径。"""
    n = name.lower()
    if "grouped_fp8_gemm" in n:
        if "masked" in n:
            return "MoE grouped GEMM (masked)"
        if "contiguous" in n:
            return "MoE grouped GEMM (contiguous)"
        return "MoE grouped GEMM"
    if "deep_ep" in n:
        return "deep_ep 通信"
    if "sparse_attn" in n or "mla" in n or "attn" in n or "attention" in n or "fmha" in n:
        return "Attention (decode)" if ("mla" in n or "headshare" in n or "decode" in n) else "Attention"
    if "cijk" in n or "gemm" in n or "nvjet" in n or "cublaslt" in n:
        return "Dense GEMM"
    if "memcpy" in n or "memset" in n:
        return "Memcpy/Memset"
    for k in ("rotary", "rms", "act_and_mul", "quant", "gate", "topk", "softmax",
              "gather", "allgather", "all_reduce", "allreduce", "concat", "copy",
              "cast", "norm", "index", "arange", "fill", "cache", "every"):
        if k in n:
            return "逐元素/辅助/集合通信"
    return "其他 kernel"


def rank_order(name):
    out = []
    for part in os.path.basename(name).replace(".", "_").split("_"):
        digits = ""
        if part.startswith("rank") and part[4:].isdigit():
            digits = part[4:]
        elif len(part) > 1 and part[0] == "p" and part[1:].isdigit():
            digits = part[1:]
        if digits:
            out.append((0, int(digits)))
    return out or [(1, os.path.basename(name))]


def rank_key(name):
    """从 trace 文件名提取 rank 标识, 忽略时间戳前缀。

    nmz9/nmz106 的文件名带不同时间戳 (1796608514... vs 1796631226...),
    按完整文件名匹配会全部"无法对齐"; 实际两者 TP-0..TP-7 一一对应。
    """
    n = os.path.basename(name)
    m = re.search(r"(TP[-_]?\d+[-_]DP[-_]?\d+[-_]EP[-_]?\d+)", n, re.I)
    if m:
        return re.sub(r"[-_]", "-", m.group(1)).upper()
    for pat in (r"rank(\d+)", r"^p(\d+)"):
        m = re.search(pat, n, re.I)
        if m:
            return f"RANK{int(m.group(1))}"
    return n


def read_client(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            rows = [ln for ln in f if ln.strip()]
    except OSError:
        return {}
    for ln in reversed(rows):
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, list) and obj:
            obj = obj[-1]
        if isinstance(obj, dict) and any(
            k in obj for k in ("mean_tpot_ms", "mean_ttft_ms", "mean_e2e_latency_ms")
        ):
            return obj
    return {}


def _dig(obj, *keys):
    for k in keys:
        if isinstance(obj, dict) and k in obj:
            return obj[k]
    return None


def _get_path(params, dotted):
    cur = params
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    if isinstance(cur, list):
        return ",".join(str(x) for x in cur)
    return cur


def read_params(dirpath, rank_count=0):
    """读取 prof_params.json, 缺失时从 server_info.json 尽量兜底。"""
    path = os.path.join(dirpath, "prof_params.json")
    params = {}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                params = loaded
        except (OSError, json.JSONDecodeError):
            pass
    si_path = os.path.join(dirpath, "server_info.json")
    if os.path.exists(si_path):
        try:
            with open(si_path, encoding="utf-8") as f:
                si = json.load(f)
        except (OSError, json.JSONDecodeError):
            si = {}
        if si:
            params.setdefault("dp_size", _dig(si, "dp_size", "data_parallel_size"))
            params.setdefault("tp_size", _dig(si, "tp_size", "tensor_parallel_size"))
            params.setdefault("model", _dig(si, "model_path", "model", "served_model_name"))
            params.setdefault("max_running_requests", _dig(si, "max_running_requests"))
    params.setdefault("ranks", rank_count)
    return params


def _comparable_value(key, value):
    """模型在两节点挂载路径不同但 basename 相同时视为同一个模型。"""
    if value is None:
        return None
    s = str(value)
    if key == "model":
        return os.path.basename(s.rstrip("/"))
    return s


def compare_params(base, tgt):
    """返回 (matches, mismatches, unavailable)。每项为 (展示名, base 值, target 值)。"""
    matches, mismatches, unavailable = [], [], []
    for key, name, critical in PARAM_FIELDS:
        b = _comparable_value(key, _get_path(base, key))
        t = _comparable_value(key, _get_path(tgt, key))
        if b is None or t is None:
            unavailable.append((name, b, t, critical))
        elif str(b) != str(t):
            mismatches.append((name, b, t, critical))
        else:
            matches.append((name, b, critical))
    return matches, mismatches, unavailable


def load_profile(dirpath, steps, label):
    kernels = read_csv(os.path.join(dirpath, "prof_kernels.csv"))
    ranks = read_csv(os.path.join(dirpath, "prof_ranks.csv"))
    sched = read_csv(os.path.join(dirpath, "prof_sched.csv"))
    if not kernels and not ranks:
        raise SystemExit(f"[ERROR] {label} ({dirpath}) 没有 prof_kernels.csv / prof_ranks.csv, "
                         f"请先运行 python3 sglang/prof_analyze.py {dirpath}")

    denom = float(max(1, steps) * max(1, len(ranks)))
    span_s = sum(fnum(r, "span_s") for r in ranks)
    busy_s = sum(fnum(r, "gpu_busy_s") for r in ranks)
    sched_sums = {}
    for key in ("gaps_total_ms", "comm_ms", "comm_dispatch_ms", "comm_combine_ms",
                "comm_notify_ms", "comm_other_ms", "head_gap_ms", "tail_gap_ms",
                "span_active_ms", "comm_exposed_ms", "comm_hidden_ms"):
        sched_sums[key] = sum(fnum(r, key) for r in sched)

    kmap = {}
    catmap = {}
    for row in kernels:
        name = row.get("kernel", "")
        if not name:
            continue
        ms = fnum(row, "total_ms")
        cnt = fnum(row, "count")
        per = ms / denom
        kmap[name] = {
            "ms_per_step_rank": per,
            "count_per_step_rank": cnt / denom,
            "share_pct": fnum(row, "share_pct"),
            "mean_us": fnum(row, "mean_us"),
        }
        cat = categorize(name)
        c = catmap.setdefault(cat, {"ms": 0.0, "count": 0.0})
        c["ms"] += per
        c["count"] += cnt / denom

    driver = (read_client(os.path.join(dirpath, "perf_pass", "driver.jsonl"))
              or read_client(os.path.join(dirpath, "driver.jsonl")))
    rank_rows = sorted(ranks, key=lambda r: rank_order(r.get("file", "")))

    return {
        "label": label, "dir": dirpath, "steps": steps,
        "ranks": len(ranks), "events": sum(int(fnum(r, "events")) for r in ranks),
        "span_ms_step_rank": span_s * 1000.0 / denom,
        "busy_ms_step_rank": busy_s * 1000.0 / denom,
        "busy_pct": (busy_s / span_s * 100.0) if span_s else 0.0,
        "kernel_ms_step_rank": sum(fnum(r, "total_ms") for r in kernels) / denom,
        "sched": {k: v / denom for k, v in sched_sums.items()},
        "kernels": kmap, "categories": catmap,
        "rank_rows": rank_rows,
        "driver": driver,
        "params": read_params(dirpath, len(ranks)),
    }


def delta_row(label, base, target, unit="", better="auto"):
    diff = target - base
    if better == "neutral":
        verdict = "变化" if diff else "持平"
    elif better == "lower":
        verdict = "变好" if diff < 0 else ("变差" if diff > 0 else "持平")
    else:
        verdict = "变好" if diff > 0 else ("变差" if diff < 0 else "持平")
    pct = f"{diff / base * 100.0:+.1f}%" if base else "n/a"
    return (label, f"{base:.3f}{unit}", f"{target:.3f}{unit}",
            f"{diff:+.3f}{unit}", pct, verdict)


def kernel_diffs(base, tgt):
    diffs = []
    for name in set(base["kernels"]) | set(tgt["kernels"]):
        b = base["kernels"].get(name, {}).get("ms_per_step_rank", 0.0)
        t = tgt["kernels"].get(name, {}).get("ms_per_step_rank", 0.0)
        diffs.append((t - b, name, b, t))
    diffs.sort(key=lambda x: x[0])
    return diffs


def findings_for(base, tgt, diffs, param_status):
    """结构化结论: (级别, 文本)。级别 critical/warn/info。"""
    out = []
    matches, mismatches, unavailable = param_status
    critical_bad = [x for x in mismatches if x[3]]
    if critical_bad:
        names = "、".join(x[0] for x in critical_bad)
        out.append(("critical", f"抓取参数不一致 ({names}), 本次差异**不能**直接归因于节点/版本性能"))
    elif mismatches:
        names = "、".join(x[0] for x in mismatches)
        out.append(("warn", f"非关键参数不同 ({names}), 对账时留意口径"))
    if unavailable:
        names = "、".join(x[0] for x in unavailable)
        out.append(("warn", f"以下参数缺失, 无法校验: {names} (老抓包没有 prof_params.json 属正常)"))

    if base["ranks"] != tgt["ranks"]:
        out.append(("warn", f"rank 数不同 ({base['ranks']} → {tgt['ranks']}), "
                            "TP/DP 拓扑变化本身会改变通信模式"))
    bp = tgt["busy_pct"] - base["busy_pct"]
    if abs(bp) >= 1.0:
        out.append(("info", f"GPU busy {base['busy_pct']:.1f}% → {tgt['busy_pct']:.1f}% "
                            f"({bp:+.1f}pp)"))
    ce = tgt["sched"]["comm_exposed_ms"] - base["sched"]["comm_exposed_ms"]
    if abs(ce) >= 0.1:
        out.append(("info", f"通信暴露 {base['sched']['comm_exposed_ms']:.2f} → "
                            f"{tgt['sched']['comm_exposed_ms']:.2f} ms/step/rank ({ce:+.2f})"))
    kd = tgt["kernel_ms_step_rank"] - base["kernel_ms_step_rank"]
    if abs(kd) >= 0.1:
        out.append(("info", f"kernel 累计 {base['kernel_ms_step_rank']:.2f} → "
                            f"{tgt['kernel_ms_step_rank']:.2f} ms/step/rank ({kd:+.2f})"))
    return out


def render_md(base, tgt, top, steps, param_status=None):
    if param_status is None:
        param_status = compare_params({}, {})
    diffs = kernel_diffs(base, tgt)
    L = []
    L.append(f"# Profiler 跨节点对比: {base['label']} vs {tgt['label']}")
    L.append("")
    L.append(f"> 口径: 所有耗时按 **每 step 每 rank** 归一 (steps={steps}, "
             f"ranks {base['ranks']} → {tgt['ranks']})。")
    L.append("")

    matches, mismatches, unavailable = param_status
    L.append("## 1. 参数一致性")
    L.append("")
    if mismatches:
        L.append("| 参数 | 基线 | 对比 | 关键 |")
        L.append("|---|---|---|---|")
        for name, b, t, critical in mismatches:
            L.append(f"| {name} | {b} | {t} | {'是' if critical else '否'} |")
        L.append("")
        if any(x[3] for x in mismatches):
            L.append("> **警告: 关键参数不一致, 差异不能直接归因于节点/版本性能。**")
            L.append("")
    else:
        L.append(f"关键参数一致 ({len(matches)} 项)。" if matches else "没有可用的参数快照。")
        L.append("")
    if unavailable:
        L.append("缺失参数: " + "、".join(x[0] for x in unavailable) + "。")
        L.append("")

    L.append("## 2. 总览")
    L.append("")
    L.append(f"| 指标 | {base['label']} | {tgt['label']} | 差值 | 相对 |")
    L.append("|---|---:|---:|---:|---:|")
    overview = [
        delta_row("GPU busy 占比 (%)", base["busy_pct"], tgt["busy_pct"]),
        delta_row("窗口 span (ms/step/rank)", base["span_ms_step_rank"], tgt["span_ms_step_rank"]),
        delta_row("kernel 累计 (ms/step/rank)", base["kernel_ms_step_rank"], tgt["kernel_ms_step_rank"]),
        delta_row("空档 gap (ms/step/rank)", base["sched"]["gaps_total_ms"], tgt["sched"]["gaps_total_ms"]),
        delta_row("通信暴露 (ms/step/rank)", base["sched"]["comm_exposed_ms"], tgt["sched"]["comm_exposed_ms"]),
        delta_row("dispatch (ms/step/rank)", base["sched"]["comm_dispatch_ms"], tgt["sched"]["comm_dispatch_ms"]),
        delta_row("combine (ms/step/rank)", base["sched"]["comm_combine_ms"], tgt["sched"]["comm_combine_ms"]),
    ]
    for row in overview:
        L.append("| " + " | ".join(row[:5]) + " |")
    L.append("")

    L.append("## 3. 自动结论")
    L.append("")
    findings = findings_for(base, tgt, diffs, param_status)
    for level, text in findings:
        prefix = "**" if level == "critical" else ""
        L.append(f"- {prefix}{text}{prefix}")
    if not findings:
        L.append("- 两次抓取的指标差异很小, 未发现显著变化。")
    L.append("")

    L.append("## 4. 按类别聚合的差异")
    L.append("")
    L.append("| 类别 | 基线 | 对比 | Δ |")
    L.append("|---|---:|---:|---:|")
    catdiffs = []
    for cat in set(base["categories"]) | set(tgt["categories"]):
        b = base["categories"].get(cat, {}).get("ms", 0.0)
        t = tgt["categories"].get(cat, {}).get("ms", 0.0)
        catdiffs.append((t - b, cat, b, t))
    catdiffs.sort(key=lambda x: abs(x[0]), reverse=True)
    for d, cat, b, t in catdiffs:
        L.append(f"| {cat} | {b:.3f} | {t:.3f} | {d:+.3f} |")
    L.append("")

    L.append(f"## 5. Kernel 差异 Top{top} (按 |Δ ms/step/rank|)")
    L.append("")
    L.append(f"| # | kernel | 类别 | {base['label']} | {tgt['label']} | Δ | Δ% |")
    L.append("|---|---|---|---:|---:|---:|---:|")
    for i, (d, name, b, t) in enumerate(sorted(diffs, key=lambda x: abs(x[0]), reverse=True)[:top], 1):
        pct = f"{d / b * 100:+.1f}%" if b else "n/a"
        nm = name if len(name) <= 70 else name[:67] + "..."
        L.append(f"| {i} | `{html.escape(nm)}` | {categorize(name)} | {b:.3f} | {t:.3f} | "
                 f"{d:+.3f} | {pct} |")
    L.append("")

    L.append("## 6. 逐 rank 差异")
    L.append("")
    L.append("| rank | 基线 busy% | 对比 busy% | Δ |")
    L.append("|---|---:|---:|---:|")
    br = {rank_key(r.get("file", "")): fnum(r, "busy_pct") for r in base["rank_rows"]}
    tr = {rank_key(r.get("file", "")): fnum(r, "busy_pct") for r in tgt["rank_rows"]}
    for key in sorted(set(br) | set(tr), key=rank_order):
        b, t = br.get(key), tr.get(key)
        if b is None or t is None:
            L.append(f"| {key} | {'-' if b is None else f'{b:.1f}'} | "
                     f"{'-' if t is None else f'{t:.1f}'} | 无法对齐 |")
        else:
            L.append(f"| {key} | {b:.1f} | {t:.1f} | {t - b:+.1f}pp |")
    L.append("")

    for prof in (base, tgt):
        drv = prof["driver"]
        if not drv:
            continue
        keys = [k for k in ("mean_tpot_ms", "mean_ttft_ms", "output_throughput",
                            "request_throughput") if k in drv]
        if keys:
            L.append(f"{prof['label']} 客户端指标: " + ", ".join(
                f"{k}={drv[k]:.3f}" if isinstance(drv[k], (int, float)) else f"{k}={drv[k]}"
                for k in keys))
            L.append("")
    return "\n".join(L)


def render_html(base, tgt, top, steps, md_text="", param_status=None):
    """独立的结论式看板: 顶部卡片 + 分类条形 + 明细表。"""
    if param_status is None:
        param_status = compare_params({}, {})
    matches, mismatches, unavailable = param_status
    diffs = kernel_diffs(base, tgt)
    findings = findings_for(base, tgt, diffs, param_status)
    title = html.escape(f"{base['label']} vs {tgt['label']} · Profiler 对比")

    def esc(x):
        return html.escape(str(x))

    # ---- 参数状态卡片 ----
    if mismatches:
        critical = [x for x in mismatches if x[3]]
        cls = "bad" if critical else "warn"
        head = "参数不一致" if critical else "非关键参数差异"
        items = "".join(
            f"<li>{esc(n)}: <b>{esc(b)}</b> → <b>{esc(t)}</b>"
            f"{' <span class=tag>关键</span>' if c else ''}</li>"
            for n, b, t, c in sorted(mismatches, key=lambda x: not x[3])
        )
        param_card = (f'<div class="card {cls}"><div class="ct">{head}</div>'
                      f'<ul>{items}</ul>'
                      + ("<p class=why>关键参数不同, 以下性能差异不能直接归因于节点或版本。</p>"
                         if critical else "")
                      + "</div>")
    elif unavailable:
        param_card = (f'<div class="card warn"><div class="ct">参数未校验</div>'
                      f'<p>缺少 prof_params.json, 无法确认是否同口径。缺失: '
                      f'{esc("、".join(x[0] for x in unavailable))}</p></div>')
    else:
        param_card = (f'<div class="card ok"><div class="ct">参数一致 ✓</div>'
                      f'<p>{len(matches)} 项抓取参数完全相同, 可比。</p></div>')

    # ---- 核心指标卡片 ----
    def pct_change(b, t):
        if not b:
            return "n/a"
        return f"{(t - b) / b * 100:+.1f}%"

    def metric_card(name, b, t, unit="ms", digits=1, lower_better=True):
        diff = t - b
        good = diff < 0 if lower_better else diff > 0
        cls = "flat" if abs(diff) < 0.05 else ("ok" if good else "bad")
        return (f'<div class="metric {cls}"><div class="ml">{esc(name)}</div>'
                f'<div class="mv">{t:.{digits}f}<span class="mu">{unit}</span></div>'
                f'<div class="md">{diff:+.{digits}f} ({pct_change(b, t)}) vs {esc(base["label"])}</div>'
                f'<div class="mb">{b:.{digits}f} → {t:.{digits}f}</div></div>')

    metrics = "".join([
        metric_card("每步耗时 (kernel 累计)", base["kernel_ms_step_rank"],
                    tgt["kernel_ms_step_rank"]),
        metric_card("通信暴露", base["sched"]["comm_exposed_ms"],
                    tgt["sched"]["comm_exposed_ms"]),
        metric_card("dispatch", base["sched"]["comm_dispatch_ms"],
                    tgt["sched"]["comm_dispatch_ms"]),
        metric_card("GPU busy", base["busy_pct"], tgt["busy_pct"], "%", 1,
                    lower_better=False),
    ])

    # ---- 结论 ----
    finding_items = "".join(
        f'<li class="{esc(lv)}">{html.escape(txt).replace("**", "")}</li>'
        for lv, txt in findings
    ) or '<li>两次抓取差异很小</li>'

    # ---- 分类差异条 ----
    catdiffs = []
    for cat in set(base["categories"]) | set(tgt["categories"]):
        b = base["categories"].get(cat, {}).get("ms", 0.0)
        t = tgt["categories"].get(cat, {}).get("ms", 0.0)
        catdiffs.append((t - b, cat, b, t))
    catdiffs.sort(key=lambda x: abs(x[0]), reverse=True)
    max_abs = max((abs(x[0]) for x in catdiffs), default=1.0) or 1.0
    bars = []
    for d, cat, b, t in catdiffs[:6]:
        w = min(100.0, abs(d) / max_abs * 100)
        cls = "up" if d > 0.005 else ("down" if d < -0.005 else "flat")
        bars.append(
            f'<div class="bar-row"><div class="bar-name">{esc(cat)}</div>'
            f'<div class="bar-track"><div class="bar {cls}" style="width:{w:.1f}%"></div></div>'
            f'<div class="bar-val {cls}">{d:+.2f}</div>'
            f'<div class="bar-num">{b:.2f} → {t:.2f}</div></div>'
        )

    # ---- kernel Top 表 (只列 |Δ| 最大的, 名字缩短) ----
    krows = []
    for i, (d, name, b, t) in enumerate(
        sorted(diffs, key=lambda x: abs(x[0]), reverse=True)[:top], 1
    ):
        short = name if len(name) <= 54 else name[:51] + "..."
        pct = f"{d / b * 100:+.0f}%" if b else "n/a"
        cls = "up" if d > 0.005 else ("down" if d < -0.005 else "flat")
        krows.append(
            f'<tr><td>{i}</td><td title="{esc(name)}">{esc(short)}</td>'
            f'<td>{esc(categorize(name))}</td><td>{b:.2f}</td><td>{t:.2f}</td>'
            f'<td class="{cls}">{d:+.2f}</td><td class="{cls}">{pct}</td></tr>'
        )

    # ---- 逐 rank 表 ----
    br = {rank_key(r.get("file", "")): fnum(r, "busy_pct") for r in base["rank_rows"]}
    tr = {rank_key(r.get("file", "")): fnum(r, "busy_pct") for r in tgt["rank_rows"]}
    rrows = []
    for key in sorted(set(br) | set(tr), key=rank_order):
        b, t = br.get(key), tr.get(key)
        if b is None or t is None:
            rrows.append(f'<tr><td>{esc(key)}</td><td>{b if b is not None else "-"}</td>'
                         f'<td>{t if t is not None else "-"}</td><td>无法对齐</td></tr>')
        else:
            cls = "up" if t - b > 0.05 else ("down" if t - b < -0.05 else "flat")
            rrows.append(f'<tr><td>{esc(key)}</td><td>{b:.1f}</td><td>{t:.1f}</td>'
                         f'<td class="{cls}">{t - b:+.1f}pp</td></tr>')

    client = []
    for prof in (base, tgt):
        drv = prof["driver"]
        if drv and "mean_tpot_ms" in drv:
            client.append(f'<li>{esc(prof["label"])}: TPOT {float(drv["mean_tpot_ms"]):.2f} ms'
                          + (f', TTFT {float(drv["mean_ttft_ms"]):.1f} ms'
                             if "mean_ttft_ms" in drv else "") + "</li>")
    client_html = ("<div class=card><div class=ct>客户端指标 (对账参考)</div><ul>"
                   + "".join(client) + "</ul></div>") if client else ""

    return f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>{title}</title>
<style>
:root{{--bg:#f4f6f9;--surface:#fff;--fg:#111827;--muted:#6b7280;--line:#e5e9f0;--accent:#4f46e5;--ok:#059669;--ok-bg:#ecfdf5;--ok-line:#a7f3d0;--bad:#e11d48;--bad-bg:#fff1f2;--bad-line:#fecdd3;--warn:#d97706;--warn-bg:#fffbeb;--warn-line:#fde68a}}
*{{box-sizing:border-box}}
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;padding:30px 32px 48px;background:linear-gradient(180deg,#fafbfc 0,var(--bg) 320px);color:var(--fg);font-size:13px;line-height:1.5}}
h1{{font-size:23px;font-weight:680;letter-spacing:-.02em;margin:0 0 6px;display:flex;align-items:center;gap:11px}}
h1::before{{content:"";width:5px;height:23px;border-radius:3px;background:linear-gradient(180deg,#818cf8,var(--accent));flex:none}}
h2{{font-size:12px;font-weight:650;letter-spacing:.09em;text-transform:uppercase;color:#94a3b8;margin:28px 0 10px}}
.sub{{color:var(--muted);margin:0 0 22px;font-size:12px}}
.card{{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px 20px;margin-bottom:12px;box-shadow:0 1px 2px rgba(16,24,40,.04),0 2px 8px rgba(16,24,40,.03)}}
.card.ok{{background:var(--ok-bg);border-color:var(--ok-line);border-left:4px solid var(--ok)}} .card.bad{{background:var(--bad-bg);border-color:var(--bad-line);border-left:4px solid var(--bad)}} .card.warn{{background:var(--warn-bg);border-color:var(--warn-line);border-left:4px solid var(--warn)}}
.ct{{font-weight:650;margin-bottom:6px}} .card p{{margin:4px 0;color:#4b5563}} .why{{color:var(--bad)!important;font-weight:650}}
.card ul{{margin:6px 0;padding-left:20px}} .card li{{margin:3px 0}}
.tag{{background:var(--bad-bg);color:var(--bad);border:1px solid var(--bad-line);font-size:11px;font-weight:600;padding:1px 7px;border-radius:999px}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:14px 0}}
.metric{{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px 18px;box-shadow:0 1px 2px rgba(16,24,40,.04);transition:transform .15s,box-shadow .15s}}
.metric:hover{{transform:translateY(-2px);box-shadow:0 6px 18px rgba(16,24,40,.08)}}
.metric.ok{{border-top:3px solid var(--ok)}} .metric.bad{{border-top:3px solid var(--bad)}} .metric.flat{{border-top:3px solid var(--line)}}
.ml{{color:var(--muted);font-size:11px;font-weight:600;letter-spacing:.04em;text-transform:uppercase}} .mv{{font-size:27px;font-weight:680;letter-spacing:-.02em;margin:6px 0;line-height:1.1;font-variant-numeric:tabular-nums}}
.mu{{font-size:13px;color:var(--muted);margin-left:3px;font-weight:500}} .md{{display:inline-block;font-weight:650;font-size:12px;padding:2px 9px;border-radius:999px;margin-top:2px}} .mb{{color:var(--muted);font-size:11px;margin-top:8px}}
.metric.ok .md{{color:var(--ok);background:var(--ok-bg)}} .metric.bad .md{{color:var(--bad);background:var(--bad-bg)}} .metric.flat .md{{color:var(--muted);background:#f3f4f6}}
ul.findings{{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:14px 18px 14px 36px;list-style:disc;box-shadow:0 1px 2px rgba(16,24,40,.04)}}
ul.findings li{{margin:6px 0}} .critical{{color:var(--bad);font-weight:650}} .warn{{color:var(--warn);font-weight:600}}
.bar-row{{display:grid;grid-template-columns:170px 1fr 70px 120px;gap:12px;align-items:center;margin:9px 0}}
.bar-name{{font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#374151}}
.bar-track{{background:#f1f3f7;border-radius:999px;height:10px;overflow:hidden}}
.bar{{height:100%;border-radius:999px}} .bar.up{{background:linear-gradient(90deg,#fb7185,var(--bad))}} .bar.down{{background:linear-gradient(90deg,#34d399,var(--ok))}}
.bar-val{{text-align:right;font-weight:650;font-variant-numeric:tabular-nums}} .bar-num{{color:var(--muted);font-size:11px;text-align:right;font-variant-numeric:tabular-nums}}
table{{border-collapse:separate;border-spacing:0;width:100%;background:var(--surface);font-size:12px;border:1px solid var(--line);border-radius:12px;overflow:hidden;box-shadow:0 1px 2px rgba(16,24,40,.03)}}
th,td{{border-bottom:1px solid var(--line);padding:9px 12px;text-align:left}}
th{{background:#f8fafc;font-weight:650;font-size:11px;letter-spacing:.03em;color:#475569;position:sticky;top:0}} td.num{{text-align:right;font-variant-numeric:tabular-nums}}
.up{{color:var(--bad)}} .down{{color:var(--ok)}} .flat{{color:var(--muted)}}
tbody tr:last-child td{{border-bottom:none}} tbody tr:hover td{{background:#fafbfc}}
.details{{margin-top:12px}} summary{{cursor:pointer;color:var(--muted);font-size:12px;padding:6px 0}} summary:hover{{color:var(--accent)}}
</style></head><body>
<h1>{title}</h1>
<div class="sub">每 step 每 rank 归一 · steps={steps} · ranks {base['ranks']} → {tgt['ranks']} · 完整明细见 prof_compare.md</div>
{param_card}
<h2>核心差异</h2>
<div class="metrics">{metrics}</div>
<h2>结论</h2>
<ul class="findings">{finding_items}</ul>
<h2>按类别聚合的差异 (ms/step/rank)</h2>
<div class="card">{''.join(bars)}</div>
<h2>Kernel 差异 Top{top}</h2>
<table><thead><tr><th>#</th><th>kernel</th><th>类别</th><th>{esc(base['label'])}</th><th>{esc(tgt['label'])}</th><th>Δ</th><th>Δ%</th></tr></thead>
<tbody>{''.join(krows)}</tbody></table>
{client_html}
<details class="details"><summary>逐 rank busy% 差异</summary>
<table><thead><tr><th>rank</th><th>{esc(base['label'])}</th><th>{esc(tgt['label'])}</th><th>Δ</th></tr></thead>
<tbody>{''.join(rrows)}</tbody></table></details>
</body></html>"""


def main():
    ap = argparse.ArgumentParser(description="对比两次 SGLang/vLLM torch profiler 抓取结果")
    ap.add_argument("base_dir")
    ap.add_argument("target_dir")
    ap.add_argument("--label-base", default="base")
    ap.add_argument("--label-target", default="target")
    ap.add_argument("--steps", type=int, default=10, help="每次抓取的 num_steps")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", default="", help="输出目录, 默认写到 target_dir")
    args = ap.parse_args()

    steps = max(1, args.steps)
    base = load_profile(args.base_dir, steps, args.label_base)
    tgt = load_profile(args.target_dir, steps, args.label_target)
    param_status = compare_params(base["params"], tgt["params"])
    out = args.out or args.target_dir
    os.makedirs(out, exist_ok=True)

    md = render_md(base, tgt, args.top, steps, param_status)
    md_path = os.path.join(out, "prof_compare.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md + "\n")

    csv_path = os.path.join(out, "prof_compare.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kernel", "category", "base_ms_step_rank", "target_ms_step_rank",
                    "delta_ms_step_rank", "delta_pct", "base_share_pct", "target_share_pct"])
        for name in sorted(set(base["kernels"]) | set(tgt["kernels"])):
            b = base["kernels"].get(name, {})
            t = tgt["kernels"].get(name, {})
            bm = b.get("ms_per_step_rank", 0.0)
            tm = t.get("ms_per_step_rank", 0.0)
            d = tm - bm
            w.writerow([name, categorize(name), f"{bm:.6f}", f"{tm:.6f}",
                        f"{d:.6f}", f"{(d / bm * 100.0) if bm else 0:.2f}",
                        f"{b.get('share_pct', 0):.2f}", f"{t.get('share_pct', 0):.2f}"])

    html_path = os.path.join(out, "prof_compare.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(render_html(base, tgt, args.top, steps, md, param_status))

    print(md)
    print(f"[INFO] 对比报告: {md_path}", file=sys.stderr)
    print(f"[INFO] 差异明细: {csv_path}", file=sys.stderr)
    print(f"[INFO] 可视化看板: {html_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
