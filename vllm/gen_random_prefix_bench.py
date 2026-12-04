#!/usr/bin/env python3
"""按目标 prefix cache 命中率生成 vLLM 官方 benchmark 命令。

数据集: --dataset-name random + --random-prefix-len
机制: RandomDataset 只生成一次固定前缀 P，所有请求共享；每条请求再拼一段随机 context C。
     第 1 条请求 prefix miss，其余 N-1 条命中 prefix。

命中率模型 (vLLM metrics 的 prefix_cache_hits_total / prefix_cache_queries_total):
    hit_rate = (N - 1) * (P // block_size) / (N * ((P + C) // block_size))

反推 (给定目标命中率 H、总输入长度 L = P + C、请求数 N):
    P = floor(H * L * N / (N - 1) / block_size) * block_size
    C = L - P
    约束: H < (N - 1) / N，且 C >= block_size

用法示例:
    # 目标 90% 命中率，总输入 4096，100 条请求
    python3 gen_random_prefix_bench.py --target-hit-rate 0.90 --total-input-len 4096 --num-prompts 100

    # 只反算已有参数组合的命中率
    python3 gen_random_prefix_bench.py --prefix-len 4096 --context-len 512 --num-prompts 100 --calc-only

    # 目标 99% 命中率，输出可直接粘贴执行的完整命令
    python3 gen_random_prefix_bench.py --target-hit-rate 0.99 --total-input-len 8192 --num-prompts 200
"""

import argparse
import math
import shlex


def hit_rate(prefix_len: int, context_len: int, num_prompts: int,
             block_size: int) -> float:
    """按 block 粒度计算理论命中率。"""
    if num_prompts < 2:
        return 0.0
    hit_blocks = (num_prompts - 1) * (prefix_len // block_size)
    query_blocks = num_prompts * ((prefix_len + context_len) // block_size)
    return hit_blocks / query_blocks if query_blocks else 0.0


def derive(target: float, total_len: int, num_prompts: int,
           block_size: int) -> tuple[int, int, float]:
    """根据目标命中率反推 prefix_len / context_len。"""
    max_hit = (num_prompts - 1) / num_prompts
    if not 0.0 <= target < max_hit:
        raise ValueError(
            f"目标命中率 {target:.4f} 不可达：N={num_prompts} 时上限为 "
            f"{max_hit:.4f}（首条请求必然 miss）。请增大 --num-prompts 或降低目标。"
        )
    if total_len < 2 * block_size:
        raise ValueError(
            f"--total-input-len {total_len} 太小，至少需要 {2 * block_size} "
            f"(2 个 block)"
        )

    p_ideal = target * total_len * num_prompts / (num_prompts - 1)
    prefix_len = int(math.floor(p_ideal / block_size)) * block_size
    # context 至少保留一个 block，否则 --random-input-len 可能触发源码的 min_total_input 校验
    max_prefix = ((total_len - block_size) // block_size) * block_size
    prefix_len = min(prefix_len, max_prefix)
    context_len = total_len - prefix_len
    return prefix_len, context_len, hit_rate(prefix_len, context_len,
                                             num_prompts, block_size)


def build_command(args: argparse.Namespace, prefix_len: int,
                  context_len: int) -> list[str]:
    cmd = [
        "vllm", "bench", "serve",
        "--backend", args.backend,
        "--base-url", args.base_url,
        "--model", args.model,
        "--tokenizer", args.tokenizer,
        "--dataset-name", "random",
        "--random-prefix-len", str(prefix_len),
        "--random-input-len", str(context_len),
        "--random-range-ratio", "0",
        "--num-prompts", str(args.num_prompts),
        "--output-len", "1",
        "--request-rate", args.request_rate,
        "--max-concurrency", str(args.max_concurrency),
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "95,99",
        "--disable-tqdm",
    ]
    if args.output_file:
        cmd += ["--output-file", args.output_file]
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="按目标 prefix cache 命中率生成 vLLM random+prefix benchmark 命令",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--target-hit-rate", type=float, default=None,
                        help="目标命中率，如 0.90；需小于 (N-1)/N")
    parser.add_argument("--total-input-len", type=int, default=4096,
                        help="总输入长度 = prefix_len + context_len (默认 4096)")
    parser.add_argument("--num-prompts", type=int, default=100,
                        help="请求数 N (默认 100)")
    parser.add_argument("--block-size", type=int, default=16,
                        help="prefix cache block 大小 (默认 16)")
    parser.add_argument("--prefix-len", type=int, default=None,
                        help="--calc-only 模式下直接指定 prefix 长度")
    parser.add_argument("--context-len", type=int, default=None,
                        help="--calc-only 模式下直接指定 context 长度")
    parser.add_argument("--calc-only", action="store_true",
                        help="只反算命中率，不生成命令")
    parser.add_argument("--backend", default="openai")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen3-8b")
    parser.add_argument("--tokenizer", default="/model/Qwen3-8B")
    parser.add_argument("--request-rate", default="inf")
    parser.add_argument("--max-concurrency", type=int, default=16)
    parser.add_argument("--output-file", default=None)
    args = parser.parse_args()

    if args.num_prompts < 2:
        parser.error("--num-prompts 至少为 2")

    if args.calc_only or args.prefix_len is not None or args.context_len is not None:
        if args.prefix_len is None or args.context_len is None:
            parser.error("--calc-only 需要同时指定 --prefix-len 和 --context-len")
        prefix_len, context_len = args.prefix_len, args.context_len
        actual = hit_rate(prefix_len, context_len, args.num_prompts,
                          args.block_size)
    else:
        if args.target_hit_rate is None:
            parser.error("请指定 --target-hit-rate，或使用 --calc-only")
        prefix_len, context_len, actual = derive(
            args.target_hit_rate, args.total_input_len, args.num_prompts,
            args.block_size,
        )

    target_str = (f"{args.target_hit_rate:.4f}" if args.target_hit_rate is not None
                  else "n/a")
    print(f"# 目标命中率: {target_str}")
    print(f"# 理论命中率: {actual:.4f} ({actual * 100:.2f}%)")
    print(f"# prefix_len (P) = {prefix_len}, context_len (C) = {context_len}, "
          f"N = {args.num_prompts}, block_size = {args.block_size}")
    print("# 注意: 高并发且 request-rate=inf 时若多个请求同批进入 scheduler，"
          "首轮可能出现额外 miss；务必用 /metrics delta 实测校验")

    if not args.calc_only:
        cmd = build_command(args, prefix_len, context_len)
        print(" ".join(shlex.quote(x) for x in cmd))


if __name__ == "__main__":
    main()
