#!/usr/bin/env python3
"""对比两次 torch profiler 抓取 (例如不同节点 / 不同版本) 的性能差异。

输入是两个 prof 目录, 每个目录应含 prof_analyze.py 产出的:
    prof_kernels.csv  kernel,count,total_ms,mean_us,share_pct
    prof_ranks.csv    file,span_s,gpu_busy_s,busy_pct,events,parse_s
    prof_sched.csv    gaps/comm/head/tail gap 等
可选读取 driver.jsonl / perf_pass/driver.jsonl 里的客户端 TPOT 做对账。

所有耗时指标统一归一到 "每 step 每 rank 的毫秒数", 这样两次抓取即使
rank 数或 num_steps 不同也可以直接比较。

用法:
    python3 sglang/prof_compare.py <BASE_DIR> <TARGET_DIR> \
        [--label-base nmz106] [--label-target nmz9] \
        [--steps 10] [--top 20] [--out DIR]

输出:
    <out>/prof_compare.md      人类可读差异报告 (含自动结论)
    <out>/prof_compare.csv     kernel 级差异明细
    <out>/prof_compare.html    可直接打开的对比看板
"""

import argparse
import csv
import html
import json
import os
import sys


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

    return {
        "label": label, "dir": dirpath, "steps": steps,
        "ranks": len(ranks), "events": sum(int(fnum(r, "events")) for r in ranks),
        "span_ms_step_rank": span_s * 1000.0 / denom,
        "busy_ms_step_rank": busy_s * 1000.0 / denom,
        "busy_pct": (busy_s / span_s * 100.0) if span_s else 0.0,
        "kernel_ms_step_rank": sum(fnum(r, "total_ms") for r in kernels) / denom,
        "sched": {k: v / denom for k, v in sched_sums.items()},
        "kernels": kmap, "categories": catmap,
        "rank_rows": sorted(ranks, key=lambda r: rank_order(r.get("file", ""))),
        "driver": driver,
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


def render_md(base, tgt, top, steps):
    L = []
    L.append(f"# Profiler 跨节点对比: {base['label']} vs {tgt['label']}")
    L.append("")
    L.append(f"> 口径: 所有耗时按 **每 step 每 rank** 归一 (steps={steps}, "
             f"ranks {base['ranks']} → {tgt['ranks']})。"
             f"基线目录 `{base['dir']}`；对比目录 `{tgt['dir']}`。")
    L.append("")

    L.append("## 1. 总览")
    L.append("")
    L.append(f"| 指标 | {base['label']} | {tgt['label']} | 差值 | 相对 | 判断 |")
    L.append("|---|---:|---:|---:|---:|---|")
    overview = [
        delta_row("GPU busy 占比 (%)", base["busy_pct"], tgt["busy_pct"], better="neutral"),
        delta_row("GPU busy (ms/step/rank)", base["busy_ms_step_rank"], tgt["busy_ms_step_rank"], better="neutral"),
        delta_row("窗口 span (ms/step/rank)", base["span_ms_step_rank"], tgt["span_ms_step_rank"], better="lower"),
        delta_row("kernel 累计 (ms/step/rank)", base["kernel_ms_step_rank"], tgt["kernel_ms_step_rank"], better="lower"),
        delta_row("有效窗口 (ms/step/rank)", base["sched"]["span_active_ms"], tgt["sched"]["span_active_ms"], better="higher"),
    ]
    for key, name in (("gaps_total_ms", "空档 gap"), ("comm_ms", "通信 kernel"),
                      ("comm_exposed_ms", "通信暴露"), ("comm_hidden_ms", "被重叠通信"),
                      ("comm_dispatch_ms", "dispatch"), ("comm_combine_ms", "combine"),
                      ("head_gap_ms", "起始空档"), ("tail_gap_ms", "收尾空档")):
        overview.append(delta_row(f"{name} (ms/step/rank)",
                                  base["sched"][key], tgt["sched"][key], better="lower"))
    for row in overview:
        L.append("| " + " | ".join(row) + " |")
    L.append("")

    L.append("## 2. 自动结论")
    L.append("")
    findings = []
    if base["ranks"] != tgt["ranks"]:
        findings.append(
            f"- 注意: 两次抓取的 rank 数不同 ({base['ranks']} → {tgt['ranks']})。"
            f"已按每 rank 归一, 但 TP/DP 拓扑变化本身会改变通信模式, 不能直接归因于节点性能。")
    bp = tgt["busy_pct"] - base["busy_pct"]
    if abs(bp) >= 1.0:
        findings.append(
            f"- GPU busy 占比 {base['busy_pct']:.1f}% → {tgt['busy_pct']:.1f}% "
            f"({bp:+.1f}pp), {'下降' if bp < 0 else '上升'}是本次最显著的整窗变化。")
    ce = tgt["sched"]["comm_exposed_ms"] - base["sched"]["comm_exposed_ms"]
    if abs(ce) >= 0.1:
        findings.append(
            f"- 通信暴露 {base['sched']['comm_exposed_ms']:.3f} → "
            f"{tgt['sched']['comm_exposed_ms']:.3f} ms/step/rank ({ce:+.3f}), "
            f"{'变多, 优先检查 NCCL/网络拓扑和 TP 组分布' if ce > 0 else '减少, 通信重叠更好'}。")
    kd = tgt["kernel_ms_step_rank"] - base["kernel_ms_step_rank"]
    if abs(kd) >= 0.1:
        findings.append(
            f"- kernel 累计耗时 {base['kernel_ms_step_rank']:.3f} → "
            f"{tgt['kernel_ms_step_rank']:.3f} ms/step/rank ({kd:+.3f})。")

    diffs = []
    for name in set(base["kernels"]) | set(tgt["kernels"]):
        b = base["kernels"].get(name, {}).get("ms_per_step_rank", 0.0)
        t = tgt["kernels"].get(name, {}).get("ms_per_step_rank", 0.0)
        diffs.append((t - b, name, b, t))
    diffs.sort(key=lambda x: x[0])
    if diffs:
        up = [d for d in diffs if d[0] > 0][-3:][::-1]
        down = [d for d in diffs if d[0] < 0][:3]
        def short(name):
            return name if len(name) <= 62 else name[:59] + "..."
        if up:
            findings.append("- 耗时增加最多的 kernel:")
            for d, name, b, t in up:
                findings.append(f"  - `{short(name)}` [{categorize(name)}] "
                                f"{b:.3f} → {t:.3f} ({d:+.3f} ms/step/rank)")
        if down:
            findings.append("- 耗时减少最多的 kernel:")
            for d, name, b, t in down:
                findings.append(f"  - `{short(name)}` [{categorize(name)}] "
                                f"{b:.3f} → {t:.3f} ({d:+.3f} ms/step/rank)")
    catdiffs = []
    for cat in set(base["categories"]) | set(tgt["categories"]):
        b = base["categories"].get(cat, {}).get("ms", 0.0)
        t = tgt["categories"].get(cat, {}).get("ms", 0.0)
        catdiffs.append((t - b, cat, b, t))
    catdiffs.sort(key=lambda x: abs(x[0]), reverse=True)
    if catdiffs:
        findings.append("- 按类别聚合的差异 Top3:")
        for d, cat, b, t in catdiffs[:3]:
            findings.append(f"  - {cat}: {b:.3f} → {t:.3f} ({d:+.3f} ms/step/rank)")
    for prof in (base, tgt):
        drv = prof["driver"]
        if not drv:
            continue
        keys = [k for k in ("mean_tpot_ms", "mean_ttft_ms", "output_throughput",
                            "request_throughput") if k in drv]
        if keys:
            findings.append(f"- {prof['label']} 客户端指标: " + ", ".join(
                f"{k}={drv[k]}" for k in keys))
    L.extend(findings if findings else ["- 两次抓取的指标差异很小, 未发现显著变化。"])
    L.append("")

    L.append(f"## 3. Kernel 差异 Top{top} (按 |Δ ms/step/rank|)")
    L.append("")
    L.append(f"| # | kernel | 类别 | {base['label']} | {tgt['label']} | Δ | Δ% |")
    L.append("|---|---|---|---:|---:|---:|---:|")
    ranked = sorted(diffs, key=lambda x: abs(x[0]), reverse=True)[:top]
    for i, (d, name, b, t) in enumerate(ranked, 1):
        pct = (d / b * 100.0) if b else 0.0
        nm = name if len(name) <= 70 else name[:67] + "..."
        L.append(f"| {i} | `{html.escape(nm)}` | {categorize(name)} | {b:.3f} | {t:.3f} | "
                 f"{d:+.3f} | {pct:+.1f}% |")
    L.append("")

    L.append("## 4. 逐 rank 差异")
    L.append("")
    L.append(f"| rank 文件 | {base['label']} busy% | {tgt['label']} busy% | Δ |")
    L.append("|---|---:|---:|---:|")
    br = {r.get("file", ""): fnum(r, "busy_pct") for r in base["rank_rows"]}
    tr = {r.get("file", ""): fnum(r, "busy_pct") for r in tgt["rank_rows"]}
    for name in sorted(set(br) | set(tr)):
        b, t = br.get(name), tr.get(name)
        if b is None or t is None:
            L.append(f"| {name} | {'-' if b is None else f'{b:.1f}'} | "
                     f"{'-' if t is None else f'{t:.1f}'} | 无法对齐 |")
        else:
            L.append(f"| {name} | {b:.1f} | {t:.1f} | {t - b:+.1f}pp |")
    L.append("")
    return "\n".join(L)


def render_html(base, tgt, top, steps, md_text):
    sections = []
    current = ""
    rows = []
    notes = []
    def flush():
        if not rows and not notes:
            return
        heading = f"<h2>{html.escape(current)}</h2>"
        if notes:
            items = []
            for text in notes:
                sub = text.startswith("  - ")
                items.append(f"<li>{'&nbsp;&nbsp;' if sub else ''}{html.escape(text[4:] if sub else text[2:])}</li>")
            sections.append(heading + "<ul>" + "".join(items) + "</ul>")
            rows.clear()
            notes.clear()
            return
        body = []
        for cells in rows:
            tds = []
            for i, cell in enumerate(cells):
                text = html.escape(cell)
                if i >= 3 and cell.startswith("+"):
                    text = f'<span style="color:#c0392b">{text}</span>'
                elif i >= 3 and cell.startswith("-"):
                    text = f'<span style="color:#1e8449">{text}</span>'
                tds.append(f"<td>{text}</td>")
            body.append("<tr>" + "".join(tds) + "</tr>")
        sections.append(heading + "<table>" + "".join(body) + "</table>")
        rows.clear()
        notes.clear()
    for line in md_text.splitlines():
        if line.startswith("## "):
            flush()
            current = line[3:].strip()
            continue
        if current.startswith("2. 自动结论"):
            if line.startswith("  - ") or line.startswith("- "):
                notes.append(line)
            continue
        if not line.startswith("|") or line.startswith("|---"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not cells or all(set(c) <= set("-: ") for c in cells):
            continue
        rows.append(cells)
    flush()
    title = html.escape(f"{base['label']} vs {tgt['label']} profiler 对比")
    return f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>{title}</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:24px;color:#1f2937;background:#f8fafc}}
h1{{font-size:20px;font-weight:600}} h2{{font-size:15px;font-weight:600;margin-top:24px}}
p{{font-size:13px;color:#64748b}}
table{{border-collapse:collapse;width:100%;font-size:12px;background:#fff;margin-bottom:12px}}
th,td{{border:1px solid #e2e8f0;padding:6px 10px;text-align:left;vertical-align:top}}
tr:nth-child(even) td{{background:#f8fafc}}
td:nth-child(n+4){{text-align:right}}
</style></head><body>
<h1>{title}</h1>
<p>每 step 每 rank 归一 · steps={steps} · ranks {base['ranks']} → {tgt['ranks']} · 完整结论见 prof_compare.md</p>
{''.join(sections)}</body></html>"""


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
    out = args.out or args.target_dir
    os.makedirs(out, exist_ok=True)

    md = render_md(base, tgt, args.top, steps)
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
        f.write(render_html(base, tgt, args.top, steps, md))

    print(md)
    print(f"[INFO] 对比报告: {md_path}", file=sys.stderr)
    print(f"[INFO] 差异明细: {csv_path}", file=sys.stderr)
    print(f"[INFO] 可视化看板: {html_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
