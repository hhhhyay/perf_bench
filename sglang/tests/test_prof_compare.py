"""prof_compare.py 的单元测试 (unittest, 无 pytest 依赖)。

运行: python3 -m unittest sglang.tests.test_prof_compare -v
"""
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sglang.prof_compare import (  # noqa: E402
    categorize,
    delta_row,
    fnum,
    load_profile,
    main,
    rank_order,
    read_client,
    render_html,
    render_md,
)


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def make_profile_dir(root, name, *, kernels=None, ranks=None, sched=None,
                     driver=None, perf_driver=None):
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    write_csv(os.path.join(d, "prof_kernels.csv"),
              ["kernel", "count", "total_ms", "mean_us", "share_pct"],
              kernels if kernels is not None else [
                  {"kernel": "nvjet_gemm_128", "count": "20", "total_ms": "10.0",
                   "mean_us": "500", "share_pct": "50"},
                  {"kernel": "mla_decode_attn", "count": "20", "total_ms": "10.0",
                   "mean_us": "500", "share_pct": "50"},
              ])
    write_csv(os.path.join(d, "prof_ranks.csv"),
              ["file", "span_s", "gpu_busy_s", "busy_pct", "events", "parse_s"],
              ranks if ranks is not None else [
                  {"file": "p0.trace.json.gz", "span_s": "1.0", "gpu_busy_s": "0.9",
                   "busy_pct": "90.0", "events": "100", "parse_s": "1.0"},
                  {"file": "p1.trace.json.gz", "span_s": "1.0", "gpu_busy_s": "0.9",
                   "busy_pct": "90.0", "events": "100", "parse_s": "1.0"},
              ])
    write_csv(os.path.join(d, "prof_sched.csv"),
              ["gaps_total_ms", "comm_ms", "comm_dispatch_ms", "comm_combine_ms",
               "comm_notify_ms", "comm_other_ms", "head_gap_ms", "tail_gap_ms",
               "span_active_ms", "comm_exposed_ms", "comm_hidden_ms"],
              sched if sched is not None else [
                  {"gaps_total_ms": "10", "comm_ms": "8", "comm_dispatch_ms": "3",
                   "comm_combine_ms": "3", "comm_notify_ms": "1", "comm_other_ms": "1",
                   "head_gap_ms": "1", "tail_gap_ms": "1", "span_active_ms": "1900",
                   "comm_exposed_ms": "2", "comm_hidden_ms": "6"},
              ])
    if driver is not None:
        with open(os.path.join(d, "driver.jsonl"), "w", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(x) for x in driver) + "\n")
    if perf_driver is not None:
        pd = os.path.join(d, "perf_pass")
        os.makedirs(pd, exist_ok=True)
        with open(os.path.join(pd, "driver.jsonl"), "w", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(x) for x in perf_driver) + "\n")
    return d


class ProfCompareUnitTest(unittest.TestCase):
    def test_categorize_shares_dashboard_taxonomy(self):
        self.assertEqual(categorize("nvjet_sgemm_128x128"), "Dense GEMM")
        self.assertEqual(categorize("cublasLtMatmul"), "Dense GEMM")
        self.assertEqual(categorize("deep_ep_dispatch"), "deep_ep 通信")
        self.assertEqual(categorize("grouped_fp8_gemm_masked"),
                         "MoE grouped GEMM (masked)")
        self.assertEqual(categorize("mla_decode_attention"), "Attention (decode)")
        self.assertEqual(categorize("memcpy_async"), "Memcpy/Memset")
        self.assertEqual(categorize("unknown_kernel"), "其他 kernel")

    def test_fnum_handles_missing_and_non_finite(self):
        self.assertEqual(fnum({}, "missing", 7.5), 7.5)
        for bad in ("", "oops", "nan", "inf", "-inf"):
            self.assertEqual(fnum({"v": bad}, "v", 3.0), 3.0, bad)
        self.assertEqual(fnum({"v": "2.5"}, "v", 3.0), 2.5)

    def test_delta_row_zero_base_and_direction(self):
        row = delta_row("x", 0.0, 1.5, unit="ms", better="lower")
        self.assertEqual(row[4], "n/a")
        self.assertEqual(row[5], "变差")
        self.assertEqual(delta_row("x", 1.0, 2.0, better="neutral")[5], "变化")
        self.assertEqual(delta_row("x", 1.0, 2.0, better="higher")[5], "变好")
        self.assertEqual(delta_row("x", 1.0, 1.0)[5], "持平")

    def test_rank_order_is_numeric(self):
        for names in (
            ["p0.trace.json.gz", "p10.trace.json.gz", "p2.trace.json.gz"],
            ["vllmprof_rank10.trace.json.gz", "vllmprof_rank0.trace.json.gz",
             "vllmprof_rank2.trace.json.gz"],
        ):
            ordered = sorted(names, key=rank_order)
            self.assertEqual([rank_order(x)[0][1] for x in ordered], [0, 2, 10], names)

    def test_read_client_prefers_perf_pass_and_skips_bad_lines(self):
        with tempfile.TemporaryDirectory() as td:
            d = make_profile_dir(
                td, "p",
                driver=[{"garbage": 1}, {"mean_tpot_ms": 99}],
                perf_driver=[{"oops": True}, {"mean_tpot_ms": 12.3, "mean_ttft_ms": 4}],
            )
            got = read_client(os.path.join(d, "perf_pass", "driver.jsonl"))
            self.assertEqual(got["mean_tpot_ms"], 12.3)
            self.assertEqual(read_client(os.path.join(d, "driver.jsonl"))["mean_tpot_ms"], 99)
            self.assertEqual(read_client(os.path.join(d, "none.jsonl")), {})

    def test_load_profile_normalizes_per_step_and_rank(self):
        with tempfile.TemporaryDirectory() as td:
            # 2 ranks x 10 steps = 20 分母; 每 kernel 10ms -> 0.5 ms/step/rank
            d = make_profile_dir(td, "p")
            prof = load_profile(d, steps=10, label="nmz106")
            self.assertEqual(prof["ranks"], 2)
            self.assertAlmostEqual(prof["kernels"]["nvjet_gemm_128"]["ms_per_step_rank"], 0.5)
            self.assertAlmostEqual(prof["busy_ms_step_rank"], 90.0)
            self.assertAlmostEqual(prof["busy_pct"], 90.0)
            self.assertAlmostEqual(prof["kernel_ms_step_rank"], 1.0)
            self.assertAlmostEqual(prof["sched"]["comm_exposed_ms"], 0.1)
            self.assertEqual(prof["categories"]["Dense GEMM"]["ms"], 0.5)
            self.assertEqual(prof["driver"], {})

    def test_load_profile_different_rank_counts_still_comparable(self):
        with tempfile.TemporaryDirectory() as td:
            a = make_profile_dir(td, "a", ranks=[
                {"file": "p0.trace.json.gz", "span_s": "2", "gpu_busy_s": "1.8",
                 "busy_pct": "90", "events": "10", "parse_s": "1"},
            ])
            b = make_profile_dir(td, "b", ranks=[
                {"file": f"p{i}.trace.json.gz", "span_s": "1", "gpu_busy_s": "0.9",
                 "busy_pct": "90", "events": "10", "parse_s": "1"} for i in range(4)
            ])
            pa = load_profile(a, 10, "a")
            pb = load_profile(b, 10, "b")
            # 2s/1rank/10step vs 4s/4rank/10step -> 200ms vs 100ms
            self.assertAlmostEqual(pa["span_ms_step_rank"], 200.0)
            self.assertAlmostEqual(pb["span_ms_step_rank"], 100.0)
            self.assertAlmostEqual(pa["busy_pct"], pb["busy_pct"])

    def test_render_md_and_html_have_single_conclusion_section(self):
        with tempfile.TemporaryDirectory() as td:
            a = make_profile_dir(td, "a", perf_driver=[{"mean_tpot_ms": 11.0}])
            b = make_profile_dir(td, "b", kernels=[
                {"kernel": "nvjet_gemm_128", "count": "20", "total_ms": "20.0",
                 "mean_us": "1000", "share_pct": "66"},
                {"kernel": "mla_decode_attn", "count": "20", "total_ms": "10.0",
                 "mean_us": "500", "share_pct": "34"},
            ], sched=[{
                "gaps_total_ms": "10", "comm_ms": "8", "comm_dispatch_ms": "3",
                "comm_combine_ms": "3", "comm_notify_ms": "1", "comm_other_ms": "1",
                "head_gap_ms": "1", "tail_gap_ms": "1", "span_active_ms": "1900",
                "comm_exposed_ms": "7", "comm_hidden_ms": "1",
            }], perf_driver=[{"mean_tpot_ms": 15.0}])
            ba = load_profile(a, 10, "nmz106")
            bb = load_profile(b, 10, "nmz9")
            md = render_md(ba, bb, 5, 10)
            self.assertIn("## 2. 自动结论", md)
            self.assertIn("通信暴露", md)
            self.assertIn("nvjet_gemm_128", md)
            self.assertIn("nmz9 客户端指标: mean_tpot_ms=15.0", md)

            html_out = render_html(ba, bb, 5, 10, md)
            self.assertEqual(html_out.count("<h2>"), 4)
            self.assertEqual(html_out.count("<table>"), 3)
            self.assertEqual(html_out.count("<ul>"), 1, "自动结论只应渲染一次")
            self.assertLess(html_out.count("<li>"), 30, "结论条目不应在每张表后重复")

    def test_main_writes_all_three_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            a = make_profile_dir(td, "a")
            b = make_profile_dir(td, "b")
            argv = ["prof_compare.py", a, b, "--label-base", "nmz106",
                    "--label-target", "nmz9", "--steps", "10", "--top", "3",
                    "--out", os.path.join(td, "out")]
            old = sys.argv
            sys.argv = argv
            try:
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    rc = main()
            finally:
                sys.argv = old
            self.assertEqual(rc, 0)
            out = os.path.join(td, "out")
            for name in ("prof_compare.md", "prof_compare.csv", "prof_compare.html"):
                self.assertTrue(os.path.getsize(os.path.join(out, name)) > 0, name)
            with open(os.path.join(out, "prof_compare.csv"), encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual({r["category"] for r in rows},
                             {"Dense GEMM", "Attention (decode)"})
            self.assertEqual([r["kernel"] for r in rows],
                             sorted(r["kernel"] for r in rows), "CSV 应按 kernel 名稳定排序")


if __name__ == "__main__":
    unittest.main()
