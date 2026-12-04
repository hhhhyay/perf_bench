#!/usr/bin/env python3
"""Optional heatmap for vLLM prefix-hit summary (aligned with sglang/gsp_prefix_plot.py)."""

import csv
import os
import sys


def main():
    summary_path, out_dir, cell = sys.argv[1:4]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib 不可用, 跳过作图")
        return
    try:
        with open(summary_path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
    except OSError:
        return
    if not rows:
        return

    case_order = []
    for row in rows:
        name = f"{row.get('input','')}/{row.get('output','')}/{row.get('specified_hit_rate_pct','')}"
        if name not in case_order:
            case_order.append(name)
    sla_order = []
    for row in rows:
        sla = row.get("request_rate", "")
        if sla not in sla_order:
            sla_order.append(sla)

    value_key = "rps" if cell == "rps" else "output_throughput_tok_s"
    grid = [[None for _ in sla_order] for _ in case_order]
    for row in rows:
        name = f"{row.get('input','')}/{row.get('output','')}/{row.get('specified_hit_rate_pct','')}"
        try:
            i = case_order.index(name)
            j = sla_order.index(row.get("request_rate", ""))
            grid[i][j] = float(row.get(value_key, ""))
        except (ValueError, KeyError):
            pass

    fig_w = max(8, len(sla_order) * 2)
    fig_h = max(4, len(case_order) * 1.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    data = [[(g if g is not None else 0) for g in row] for row in grid]
    im = ax.imshow(data, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(sla_order)), [str(s) for s in sla_order])
    ax.set_yticks(range(len(case_order)), case_order)
    ax.set_xlabel("request rate")
    ax.set_ylabel("input/output/hit%")
    ax.set_title(f"vLLM prefix hit capacity ({cell})")
    for i in range(len(case_order)):
        for j in range(len(sla_order)):
            v = grid[i][j]
            ax.text(j, i, f"{v:.1f}" if v is not None else "-",
                    ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    path = os.path.join(out_dir, f"vllm_prefix_heatmap_{cell}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[INFO] plot: {path}")


if __name__ == "__main__":
    main()
