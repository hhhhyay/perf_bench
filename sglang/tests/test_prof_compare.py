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
    compare_params,
    delta_row,
    fnum,
    load_profile,
    main,
    rank_key,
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
            self.assertIn("## 1. 参数一致性", md)
            self.assertIn("## 3. 自动结论", md)
            self.assertIn("通信暴露", md)
            self.assertIn("nvjet_gemm_128", md)
            self.assertIn("nmz9 客户端指标: mean_tpot_ms=15.000", md)

            html_out = render_html(ba, bb, 5, 10, md)
            self.assertIn("核心差异", html_out)
            self.assertIn("按类别聚合的差异", html_out)
            self.assertIn("参数未校验", html_out)
            self.assertIn("class=\"card", html_out)
            # 明细表放在 details 里, 默认收起; 结论只有一处
            self.assertEqual(html_out.count('<ul class="findings">'), 1)
            self.assertLess(html_out.count("<li>"), 30)

    def test_rank_key_ignores_timestamp_prefix(self):
        # nmz106 与 nmz9 的 trace 前缀时间戳不同, 但 TP rank 一一对应
        a = "1796608514.7836688-TP-0-DP-0-EP-0.trace.json.gz"
        b = "1796631226.88033-TP-0-DP-0-EP-0.trace.json.gz"
        self.assertEqual(rank_key(a), rank_key(b))
        self.assertEqual(rank_key(a), "TP-0-DP-0-EP-0")
        self.assertEqual(rank_key("p0.trace.json.gz"), rank_key("RANK0"))
        self.assertEqual(rank_key("vllmprof_rank10.trace.json.gz"), "RANK10")

    def test_render_md_aligns_ranks_across_timestamps(self):
        with tempfile.TemporaryDirectory() as td:
            def ranks(prefix):
                return [{"file": f"{prefix}-TP-{i}-DP-{i}-EP-{i}.trace.json.gz",
                         "span_s": "1", "gpu_busy_s": "0.9", "busy_pct": str(90 - i),
                         "events": "10", "parse_s": "1"} for i in range(2)]
            a = make_profile_dir(td, "a", ranks=ranks("1796608514.7"))
            b = make_profile_dir(td, "b", ranks=ranks("1796631226.8"))
            md = render_md(load_profile(a, 10, "a"), load_profile(b, 10, "b"), 3, 10)
            self.assertNotIn("无法对齐", md)
            self.assertIn("| TP-0-DP-0-EP-0 | 90.0 | 90.0 | +0.0pp |", md)

    def test_compare_params_detects_mismatch_and_missing(self):
        base = {"mode": "decode", "case": {"in": "64k", "out": "1k", "hit": "0"},
                "bs": 64, "dp_size": 8, "num_steps": 10, "fake_prefill": True}
        same = json.loads(json.dumps(base))
        matches, mismatches, unavailable = compare_params(base, same)
        self.assertFalse(mismatches)
        self.assertEqual(len(matches), 8)

        tgt = json.loads(json.dumps(base))
        tgt["bs"] = 32
        tgt["case"]["out"] = "4k"
        matches, mismatches, unavailable = compare_params(base, tgt)
        names = [x[0] for x in mismatches]
        self.assertIn("全局并发", names)
        self.assertIn("输出长度", names)
        self.assertTrue(all(x[3] for x in mismatches), "这些都应标记为关键参数")

        matches, mismatches, unavailable = compare_params(base, {"mode": "decode"})
        self.assertTrue(unavailable, "缺失字段应进入 unavailable")

    def test_compare_params_model_path_basename(self):
        a = {"model": "/data/model/DeepSeek-V4.1-Flash-int4"}
        b = {"model": "/public4/share/maas/DeepSeek-V4.1-Flash-int4/"}
        matches, mismatches, _ = compare_params(a, b)
        self.assertFalse(mismatches, "同一模型的不同挂载路径不应判为不一致")
        self.assertEqual(len(matches), 1)

        c = {"model": "/data/model/Other-Model"}
        matches, mismatches, _ = compare_params(a, c)
        self.assertEqual(len(mismatches), 1)
        self.assertTrue(mismatches[0][3], "模型不同仍应标记为关键参数")

    def test_load_profile_reads_params_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            a = make_profile_dir(td, "a")
            b = make_profile_dir(td, "b")
            p = {"mode": "decode", "case": {"in": "64k", "out": "1k", "hit": "0"},
                 "bs": 64, "per_dp_bs": 8, "dp_size": 8, "num_steps": 10,
                 "start_step": 1, "activities": ["CPU", "GPU"], "fake_prefill": True,
                 "num_prompts": 512, "ranks": 2, "model": "Qwen3-8B"}
            for d in (a, b):
                with open(os.path.join(d, "prof_params.json"), "w", encoding="utf-8") as f:
                    json.dump(p, f)
            pa, pb = load_profile(a, 10, "a"), load_profile(b, 10, "b")
            self.assertEqual(pa["params"]["bs"], 64)
            matches, mismatches, unavailable = compare_params(pa["params"], pb["params"])
            self.assertFalse(mismatches)
            self.assertFalse(unavailable)
            self.assertEqual(len(matches), len([x for x in __import__(
                "sglang.prof_compare", fromlist=["PARAM_FIELDS"]).PARAM_FIELDS]))

    def test_html_shows_param_warning_when_critical_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            a = make_profile_dir(td, "a")
            b = make_profile_dir(td, "b")
            base = {"mode": "decode", "case": {"in": "64k", "out": "1k", "hit": "0"},
                    "bs": 64, "per_dp_bs": 8, "dp_size": 8, "num_steps": 10,
                    "start_step": 1, "activities": ["CPU", "GPU"], "fake_prefill": False,
                    "num_prompts": 512, "ranks": 2, "model": "Qwen3-8B"}
            tgt = json.loads(json.dumps(base))
            tgt["bs"] = 32
            tgt["fake_prefill"] = True
            for d, obj in ((a, base), (b, tgt)):
                with open(os.path.join(d, "prof_params.json"), "w", encoding="utf-8") as f:
                    json.dump(obj, f)
            pa, pb = load_profile(a, 10, "a"), load_profile(b, 10, "b")
            status = compare_params(pa["params"], pb["params"])
            out = render_html(pa, pb, 3, 10, param_status=status)
            self.assertIn("参数不一致", out)
            self.assertIn("不能直接归因于节点或版本", out)
            self.assertIn('<span class=tag>关键</span>', out)
            md = render_md(pa, pb, 3, 10, status)
            self.assertIn("关键参数不一致", md)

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
