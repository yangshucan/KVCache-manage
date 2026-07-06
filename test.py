#!/usr/bin/env python3
"""
使用 LooGLE 数据集测试 SGLang 部署的 TTFT / TPOT / Cache 命中率 / 吞吐。
支持 Offline (顺序) 和 Online (并发 + 请求速率控制) 两种模式。
基于 test_router.py 风格，通过 OpenAI 兼容 API (/v1/chat/completions) 发送流式请求。

模式说明:
  - Offline (默认): 顺序逐条发送, --request-rate 不设置
  - Online: 并发发送, 通过 --request-rate 指定 QPS (Poisson 到达), --max-concurrency 控并发

用法:
  # Offline 模式 (调试 / 单条验证)
  python test.py --dataset-path dataset/longdep_qa.jsonl --shared-prefix --num-requests 30

  # Online 模式: 8 QPS, Poisson 到达, 64 并发
  python test.py --dataset-path dataset/longdep_qa.jsonl --shared-prefix \
      --num-requests 100 --request-rate 8 --max-concurrency 64 --context-limit 35000
"""

import argparse
import concurrent.futures
import json
import math
import os
import random
import statistics
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests

# tokenizer 用于理论 cache 命中率分析
try:
    from transformers import AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

# 默认地址与 test_router.py 一致
ROUTER_URL = "http://localhost:8000"


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------

def load_loogle(dataset_path: str) -> List[dict]:
    """加载 LooGLE JSONL 数据集。

    每行格式 (HuggingFace bigai-nlco/LooGLE):
      {"context": "长文档文本...", "question": "...", "answer": "...",
       "doc_id": "...", "title": "...", ...}

    同 doc_id 的记录共享同一个 context，天然适合 shared-prefix 测试。
    """
    data = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    print(f"[Data] 加载 {len(data)} 条记录")
    return data


def build_requests(
    data: List[dict],
    shared_prefix: bool = False,
    max_qa_per_doc: int = 5,
    num_requests: int = 0,
    context_limit: int = 0,
    shuffle: bool = True,
) -> Tuple[List[Tuple[str, str, str, int]], Dict[str, str]]:
    """从 LooGLE 数据构建请求列表，默认 shuffle (匹配 SGLang bench 行为)。

    Returns:
        (requests_list, doc_contexts)
        - requests_list: [(prompt, answer, doc_id, qa_idx), ...]
        - doc_contexts: {doc_id: raw_context_str}  用于理论 cache 分析
    """
    # 按 doc_id 分组
    doc_groups: Dict[str, List[dict]] = {}
    for item in data:
        doc_id = item.get("doc_id", item.get("id", ""))
        if doc_id not in doc_groups:
            doc_groups[doc_id] = []
        doc_groups[doc_id].append(item)

    print(f"[Data] 共 {len(doc_groups)} 个唯一文档")
    doc_stats = sorted([len(v) for v in doc_groups.values()], reverse=True)
    print(f"[Data] 每文档问题数: max={doc_stats[0]}, median={doc_stats[len(doc_stats)//2]}, min={doc_stats[-1]}")

    requests = []
    doc_contexts: Dict[str, str] = {}
    doc_ids = list(doc_groups.keys())

    for doc_id in doc_ids:
        items = doc_groups[doc_id]
        context = items[0].get("context", "")
        if context_limit > 0:
            context = context[:context_limit]
        doc_contexts[doc_id] = context

        for qa_idx, item in enumerate(items[:max_qa_per_doc]):
            question = item.get("question", "")
            answer = item.get("answer", "")

            if shared_prefix or qa_idx == 0:
                prompt = f"{context}\n\n{question}"
            else:
                break

            requests.append((prompt, answer, doc_id, qa_idx))

    if shuffle:
        random.seed(42)
        random.shuffle(requests)

    if num_requests > 0:
        requests = requests[:num_requests]

    print(f"[Data] 构建了 {len(requests)} 条请求 "
          f"(shared_prefix={shared_prefix}, max_qa_per_doc={max_qa_per_doc}, "
          f"shuffle={shuffle})")
    return requests, doc_contexts


# ---------------------------------------------------------------------------
# 理论 Cache 命中率分析
# ---------------------------------------------------------------------------

def analyze_theoretical_cache(
    requests_list: List[Tuple[str, str, str, int]],
    doc_contexts: Dict[str, str],
    tokenizer,
) -> List[int]:
    """计算每条请求的理论最大 cache 命中 token 数。

    模型假设:
      - 同 doc_id 的请求共享 context（前缀）。每文档有 1 条冷启动（0 缓存），
        其余 k-1 条理论上可命中全部 context tokens。
      - 理论最大值只取决于"这批请求中每个 doc 有几条"，与请求顺序（shuffle）无关。
      - 不考虑 KV cache 容量限制和淘汰策略。

    Returns:
        theoretical_cached: 与 requests_list 等长的列表，每条请求的理论缓存 token 数。
    """
    if tokenizer is None:
        return [0] * len(requests_list)

    # 预计算每个 doc 的 context token 数
    doc_ctx_tokens: Dict[str, int] = {}
    for doc_id, context in doc_contexts.items():
        doc_ctx_tokens[doc_id] = len(tokenizer.encode(context))

    # 预计算每条请求的 prompt token 数
    prompt_tokens_list = [len(tokenizer.encode(prompt)) for prompt, _, _, _ in requests_list]

    # 按 doc_id 分组（用 list 保持稳定，避免 set 导致的顺序差异）
    from collections import OrderedDict
    doc_indices: Dict[str, List[int]] = OrderedDict()
    for i, (_, _, doc_id, _) in enumerate(requests_list):
        doc_indices.setdefault(doc_id, []).append(i)

    # 每条请求的理论缓存：同 doc 的第 1 条冷启动，其余全命中
    theoretical_cached = [0] * len(requests_list)
    for doc_id, indices in doc_indices.items():
        ctx_tok = doc_ctx_tokens.get(doc_id, 0)
        for rank, idx in enumerate(indices):
            if rank > 0:  # 首个请求冷启动，后续请求命中 context
                theoretical_cached[idx] = ctx_tok

    # 打印理论分析摘要
    total_prompt = sum(prompt_tokens_list)
    total_theoretical = sum(theoretical_cached)
    theoretical_rate = total_theoretical / total_prompt * 100 if total_prompt > 0 else 0

    unique_docs = len(doc_indices)
    multi_req_docs = sum(1 for indices in doc_indices.values() if len(indices) > 1)

    print(f"\n[理论 Cache 分析]")
    print(f"  请求总数:          {len(requests_list)}")
    print(f"  涉及唯一文档数:    {unique_docs}")
    print(f"  有多请求的文档数:  {multi_req_docs}")
    print(f"  总 prompt tokens:  {total_prompt:,}")
    print(f"  总理论缓存 tokens: {total_theoretical:,}")
    print(f"  理论最大命中率:    {theoretical_rate:.1f}%")
    print(f"  (假设: 每文档 1 条冷启动，其余 k-1 条 context 全命中，与 shuffle 顺序无关)")

    return theoretical_cached


# ---------------------------------------------------------------------------
# 请求发送 & 指标采集
# ---------------------------------------------------------------------------

def send_chat_request(
    prompt: str,
    base_url: str = ROUTER_URL,
    model: str = "default",
    max_tokens: int = 256,
    temperature: float = 0.0,
    timeout: int = 300,
) -> dict:
    """发送单个 /v1/chat/completions 流式请求，采集指标。

    返回 dict:
      success, prompt_tokens, completion_tokens, cached_tokens,
      ttft_ms, tpot_ms, e2e_ms, sent_ts, done_ts, error
    """
    url = f"{base_url}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    result = {
        "success": False,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "ttft_ms": 0.0,
        "tpot_ms": 0.0,
        "e2e_ms": 0.0,
        "sent_ts": 0.0,
        "done_ts": 0.0,
        "error": "",
    }

    t_start = time.perf_counter()
    result["sent_ts"] = t_start
    first_token_ts: Optional[float] = None
    token_count = 0

    try:
        resp = requests.post(url, json=payload, stream=True, timeout=timeout)
        if resp.status_code != 200:
            # 读取错误响应体，然后关闭连接
            error_body = ""
            try:
                error_body = resp.text[:500]
            except Exception:
                pass
            resp.close()
            result["done_ts"] = time.perf_counter()
            result["error"] = f"HTTP {resp.status_code}: {error_body}"
            return result

        with resp:
            buffer = ""
            for chunk_bytes in resp.iter_content(chunk_size=None):
                buffer += chunk_bytes.decode("utf-8", errors="replace")
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line or line.startswith(":"):
                        continue
                    if line == "data: [DONE]":
                        break
                    if not line.startswith("data: "):
                        continue

                    try:
                        chunk = json.loads(line[6:])
                    except json.JSONDecodeError:
                        continue

                    now = time.perf_counter()

                    usage = chunk.get("usage")
                    if usage is not None and isinstance(usage, dict) and len(usage) > 0:
                        result["prompt_tokens"] = usage.get("prompt_tokens", 0)
                        result["completion_tokens"] = usage.get("completion_tokens", 0)
                        details = usage.get("prompt_tokens_details") or {}
                        result["cached_tokens"] = details.get("cached_tokens", 0)
                        continue

                    choices = chunk.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        if first_token_ts is None:
                            first_token_ts = now
                        token_count += 1

        t_end = time.perf_counter()
        result["done_ts"] = t_end
        result["e2e_ms"] = (t_end - t_start) * 1000

        if first_token_ts is not None:
            result["ttft_ms"] = (first_token_ts - t_start) * 1000

        if token_count > 1 and first_token_ts is not None:
            result["tpot_ms"] = (t_end - first_token_ts) / (token_count - 1) * 1000
        elif token_count == 1:
            result["tpot_ms"] = 0.0

        result["success"] = True

    except requests.Timeout:
        result["done_ts"] = time.perf_counter()
        result["error"] = "timeout"
    except requests.ConnectionError as e:
        result["done_ts"] = time.perf_counter()
        result["error"] = f"connection error: {e}"
    except Exception as e:
        result["done_ts"] = time.perf_counter()
        result["error"] = str(e)[:200]

    return result


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

# PD 分离默认地址 — 与 start_decode.sh / start_prefill.sh 保持一致
PREFILL_URL = "http://192.168.5.113:30000"
DECODE_URL  = "http://192.168.5.112:30001"


def flush_cache(prefill_url: str = "", decode_url: str = "") -> bool:
    """清空 PD 两侧 (prefill + decode) 服务端 KV cache。

    优先使用参数指定地址，否则使用模块级默认 PREFILL_URL / DECODE_URL。
    """
    ok = True
    targets = []
    if prefill_url:
        targets.append(("Prefill", prefill_url))
    else:
        targets.append(("Prefill", PREFILL_URL))
    if decode_url:
        targets.append(("Decode", decode_url))
    else:
        targets.append(("Decode", DECODE_URL))

    for name, url in targets:
        try:
            resp = requests.post(f"{url}/flush_cache", timeout=10)
            print(f"[Cache] flush_cache {name} ({url}) -> {resp.status_code}")
            if not resp.ok:
                ok = False
        except Exception as e:
            print(f"[Cache] flush_cache {name} ({url}) 失败: {e}")
            ok = False
    return ok


def health_check(base_url: str = ROUTER_URL) -> bool:
    """简单连通性检查。"""
    try:
        resp = requests.get(f"{base_url}/health", timeout=5)
        print(f"[健康检查] {base_url}/health -> {resp.status_code} {resp.text.strip()}")
        return resp.ok
    except requests.ConnectionError:
        print(f"[健康检查] {base_url}/health -> 无法连接")
        return False


def percentile(sorted_vals: List[float], p: float) -> float:
    """计算百分位数 (p: 0.0 ~ 1.0)。"""
    if not sorted_vals:
        return 0.0
    idx = int(p * len(sorted_vals))
    if idx >= len(sorted_vals):
        idx = len(sorted_vals) - 1
    return sorted_vals[idx]


# ---------------------------------------------------------------------------
# Online 模式 (并发 + Poisson 到达)
# ---------------------------------------------------------------------------

class AtomicCounter:
    """线程安全的计数器。"""
    def __init__(self):
        self._value = 0
        self._lock = threading.Lock()

    def inc(self) -> int:
        with self._lock:
            self._value += 1
            return self._value

    def get(self) -> int:
        with self._lock:
            return self._value


def run_online(
    requests_list: List[Tuple[str, str, str, int]],
    args,
    theoretical_list: List[int] = None,
) -> List[dict]:
    """Online 模式: 按 Poisson 到达速率并发发送请求。

    使用 ThreadPoolExecutor + Semaphore 控制并发数。
    请求按 Poisson 过程到达，到达间隔 = Exponential(1/rate)。
    """
    if theoretical_list is None:
        theoretical_list = [0] * len(requests_list)

    num = len(requests_list)
    semaphore = threading.Semaphore(args.max_concurrency)
    results: List[Optional[dict]] = [None] * num
    completed = AtomicCounter()

    def _worker(idx: int, prompt: str, expected: str, doc_id: str, qa_idx: int, theo_cached: int):
        """单个请求的工作线程。等待 semaphore → 发送请求 → 释放 semaphore。"""
        with semaphore:
            result = send_chat_request(
                prompt=prompt,
                base_url=args.url,
                model=args.model,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout=args.timeout,
            )
        # 附加 metadata
        result["index"] = idx
        result["doc_id"] = doc_id
        result["qa_idx"] = qa_idx
        result["theoretical_cached"] = theo_cached
        results[idx] = result

        n = completed.inc()
        if result["success"]:
            c_rate = (
                result["cached_tokens"] / result["prompt_tokens"] * 100
                if result["prompt_tokens"] > 0 else 0
            )
            theo_cached = result.get("theoretical_cached", 0)
            theo_rate = theo_cached / result["prompt_tokens"] * 100 if result["prompt_tokens"] > 0 else 0
            theo_str = f"theo={theo_rate:.0f}%" if theo_cached > 0 else ""
            print(f"[{n:>4}/{num}] #{idx} "
                  f"TTFT={result['ttft_ms']:.0f}ms  "
                  f"TPOT={result['tpot_ms']:.0f}ms  "
                  f"cache={result['cached_tokens']}/{result['prompt_tokens']}"
                  f"({c_rate:.0f}%)  {theo_str}  "
                  f"out={result['completion_tokens']}tok  "
                  f"E2E={result['e2e_ms']:.0f}ms")
        else:
            print(f"[{n:>4}/{num}] #{idx} FAILED: {result['error'][:200]}")

    print(f"\n[Online] 发送 {num} 条请求 (QPS={args.request_rate}, "
          f"max_concurrency={args.max_concurrency})")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_concurrency) as pool:
        futures = []
        next_arrival = time.perf_counter()

        for i, (prompt, expected, doc_id, qa_idx) in enumerate(requests_list):
            # 计算 Poisson 到达间隔 (第一个请求立即发出)
            if i > 0 and args.request_rate != float("inf"):
                interval = random.expovariate(args.request_rate)
                next_arrival += interval
                wait = next_arrival - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            elif i == 0:
                next_arrival = time.perf_counter()

            futures.append(pool.submit(_worker, i, prompt, expected, doc_id, qa_idx,
                                        theoretical_list[i]))

        # 等待所有完成
        concurrent.futures.wait(futures)

    # 过滤 None
    final_results = [r for r in results if r is not None]
    # 恢复原始顺序
    final_results.sort(key=lambda r: r.get("index", 0))
    return final_results


# ---------------------------------------------------------------------------
# Offline 模式 (顺序发送)
# ---------------------------------------------------------------------------

def run_offline(
    requests_list: List[Tuple[str, str, str, int]],
    args,
    theoretical_list: List[int] = None,
) -> List[dict]:
    """Offline 模式: 顺序逐条发送 (batch_size=1, 用于调试验证)。"""
    if theoretical_list is None:
        theoretical_list = [0] * len(requests_list)

    results: List[dict] = []

    print(f"\n[Offline] 顺序发送 {len(requests_list)} 条请求...")
    print(f"  Shared Prefix: {args.shared_prefix}")
    print(f"  Max Tokens:    {args.max_tokens}")
    print(f"  Temperature:   {args.temperature}")
    print()

    for i, (prompt, expected, doc_id, qa_idx) in enumerate(requests_list):
        if i > 0 and args.delay > 0:
            time.sleep(args.delay)

        doc_short = doc_id[:12] if len(doc_id) > 12 else doc_id
        doc_tag = f"{doc_short}" if not args.shared_prefix else f"{doc_short}.q{qa_idx}"
        print(f"[{i+1:>4}/{len(requests_list)}] {doc_tag} "
              f"prompt_len={len(prompt)}...", end=" ", flush=True)

        result = send_chat_request(
            prompt=prompt,
            base_url=args.url,
            model=args.model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout=args.timeout,
        )
        result["index"] = i
        result["doc_id"] = doc_id
        result["qa_idx"] = qa_idx
        result["theoretical_cached"] = theoretical_list[i]
        results.append(result)

        if result["success"]:
            c_rate = (
                result["cached_tokens"] / result["prompt_tokens"] * 100
                if result["prompt_tokens"] > 0 else 0
            )
            theo_cached_off = result.get("theoretical_cached", 0)
            theo_rate_off = theo_cached_off / result["prompt_tokens"] * 100 if result["prompt_tokens"] > 0 else 0
            theo_str_off = f"theo={theo_rate_off:.0f}%" if theo_cached_off > 0 else ""
            print(
                f"TTFT={result['ttft_ms']:.0f}ms  "
                f"TPOT={result['tpot_ms']:.0f}ms  "
                f"cache={result['cached_tokens']}/{result['prompt_tokens']}"
                f"({c_rate:.0f}%)  {theo_str_off}  "
                f"out={result['completion_tokens']}tok  "
                f"E2E={result['e2e_ms']:.0f}ms"
            )
        else:
            print(f"FAILED: {result['error'][:200]}")

    return results


# ---------------------------------------------------------------------------
# 结果展示 & 导出
# ---------------------------------------------------------------------------

def print_header(title: str, width: int = 72):
    print(f"\n{'─' * width}")
    print(f"  {title}")
    print(f"{'─' * width}")


def print_results(results: List[dict], total_time_s: float, args):
    """输出逐条结果和汇总统计，并导出文件。"""
    success = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    if not success:
        print("\n[ERROR] 所有请求均失败!")
        for r in failed:
            print(f"  - {r['error'][:100]}")
        return

    # 计算汇总值
    total_input = sum(r["prompt_tokens"] for r in success)
    total_output = sum(r["completion_tokens"] for r in success)
    total_cached = sum(r["cached_tokens"] for r in success)
    overall_cache_rate = (
        total_cached / total_input * 100 if total_input > 0 else 0.0
    )

    ttfts = [r["ttft_ms"] for r in success]
    tpots = [r["tpot_ms"] for r in success if r["tpot_ms"] > 0]
    e2es = [r["e2e_ms"] for r in success]

    sorted_ttft = sorted(ttfts)
    sorted_tpot = sorted(tpots) if tpots else [0]
    sorted_e2e = sorted(e2es)

    # ── 逐条结果 ──
    print_header("逐条请求详情")
    print(
        f"  {'#':>4}  {'Prompt':>8}  {'Output':>7}  "
        f"{'Cached':>7}  {'Cache%':>6}  "
        f"{'TTFT':>8}  {'TPOT':>8}  {'E2E':>8}  {'状态':>4}"
    )
    print(f"  {'─'*4}  {'─'*8}  {'─'*7}  {'─'*7}  {'─'*6}  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*4}")

    for i, r in enumerate(results):
        if r["success"]:
            p_tok = r["prompt_tokens"]
            o_tok = r["completion_tokens"]
            c_tok = r["cached_tokens"]
            c_pct = c_tok / p_tok * 100 if p_tok > 0 else 0.0
            print(
                f"  {i+1:>4}  {p_tok:>8}  {o_tok:>7}  "
                f"{c_tok:>7}  {c_pct:>5.1f}%  "
                f"{r['ttft_ms']:>7.0f}ms  {r['tpot_ms']:>7.0f}ms  "
                f"{r['e2e_ms']:>7.0f}ms   OK"
            )
        else:
            err_short = r["error"][:40].replace("\n", " ")
            print(
                f"  {i+1:>4}  {'─':>8}  {'─':>7}  {'─':>7}  {'─':>6}  "
                f"{'─':>8}  {'─':>8}  {'─':>8}  FAIL ({err_short})"
            )

    # ── 汇总统计 ──
    is_online = getattr(args, "request_rate", None) and args.request_rate != float("inf")

    print()
    print("=" * 72)
    print(f"{'LooGLE Benchmark 汇总统计':^68}")
    print("=" * 72)

    mode_str = "Online" if is_online else "Offline"
    print(f"\n  📊 基本指标")
    print(f"    模式:               {mode_str}")
    print(f"    模型:               {args.model}")
    print(f"    后端地址:           {args.url}")
    print(f"    Shared Prefix:      {args.shared_prefix}")
    print(f"    请求总数:           {len(results)}  (成功 {len(success)}, 失败 {len(failed)})")
    print(f"    总耗时:             {total_time_s:.2f}s")
    print(f"    吞吐:               {len(success) / total_time_s:.2f} req/s")
    print(f"    总输入 tokens:      {total_input:,}")
    print(f"    总输出 tokens:      {total_output:,}")
    print(f"    总缓存 tokens:      {total_cached:,}")
    if is_online:
        print(f"    目标 QPS:           {args.request_rate}")
        print(f"    最大并发:           {args.max_concurrency}")
        concurrency = sum(e2es) / 1000 / total_time_s if total_time_s > 0 else 0
        print(f"    实际并发:           {concurrency:.1f}")

    print(f"\n  🔥 KV Cache 命中率")
    print(f"    Overall Cache Hit:  {overall_cache_rate:.1f}%  ({total_cached:,} / {total_input:,})")
    per_req_rates = sorted([
        r["cached_tokens"] / r["prompt_tokens"] if r["prompt_tokens"] > 0 else 0
        for r in success
    ])
    print(f"    Per-request Mean:   {statistics.mean(per_req_rates)*100:.1f}%")
    print(f"    Per-request Median: {statistics.median(per_req_rates)*100:.1f}%")
    print(f"    Per-request P90:    {percentile(per_req_rates, 0.9)*100:.1f}%")

    # ── 理论 vs 实际对比 ──
    if any(r.get("theoretical_cached", 0) > 0 for r in success):
        total_theoretical = sum(r.get("theoretical_cached", 0) for r in success)
        theoretical_rate = total_theoretical / total_input * 100 if total_input > 0 else 0
        actual_vs_theoretical = (
            total_cached / total_theoretical * 100 if total_theoretical > 0 else 0
        )

        per_req_theo = sorted([
            r.get("theoretical_cached", 0) / r["prompt_tokens"] if r["prompt_tokens"] > 0 else 0
            for r in success
        ])

        print(f"\n  📊 理论 vs 实际 Cache 命中率")
        print(f"    理论最大 Overall:        {theoretical_rate:.1f}%  ({total_theoretical:,} / {total_input:,})")
        print(f"    实际 Overall:            {overall_cache_rate:.1f}%  ({total_cached:,} / {total_input:,})")
        print(f"    实际 / 理论:             {actual_vs_theoretical:.1f}%")
        print(f"    理论 Per-request Mean:   {statistics.mean(per_req_theo)*100:.1f}%")
        print(f"    实际 Per-request Mean:   {statistics.mean(per_req_rates)*100:.1f}%")
        print(f"    理论 Per-request Median: {statistics.median(per_req_theo)*100:.1f}%")
        print(f"    实际 Per-request Median: {statistics.median(per_req_rates)*100:.1f}%")

    print(f"\n  ⏱️  TTFT (Time To First Token)")
    print(f"    Mean:    {statistics.mean(sorted_ttft):>8.0f} ms")
    print(f"    Median:  {statistics.median(sorted_ttft):>8.0f} ms")
    print(f"    P90:     {percentile(sorted_ttft, 0.9):>8.0f} ms")
    print(f"    P99:     {percentile(sorted_ttft, 0.99):>8.0f} ms")
    print(f"    Min:     {min(sorted_ttft):>8.0f} ms")
    print(f"    Max:     {max(sorted_ttft):>8.0f} ms")

    if sorted_tpot:
        print(f"\n  ⏱️  TPOT (Time Per Output Token, 不含首 token)")
        print(f"    Mean:    {statistics.mean(sorted_tpot):>8.0f} ms")
        print(f"    Median:  {statistics.median(sorted_tpot):>8.0f} ms")
        print(f"    P90:     {percentile(sorted_tpot, 0.9):>8.0f} ms")
        print(f"    P99:     {percentile(sorted_tpot, 0.99):>8.0f} ms")
        print(f"    Min:     {min(sorted_tpot):>8.0f} ms")
        print(f"    Max:     {max(sorted_tpot):>8.0f} ms")

    print(f"\n  ⏱️  E2E Latency (端到端延迟)")
    print(f"    Mean:    {statistics.mean(sorted_e2e):>8.0f} ms")
    print(f"    Median:  {statistics.median(sorted_e2e):>8.0f} ms")
    print(f"    P90:     {percentile(sorted_e2e, 0.9):>8.0f} ms")
    print(f"    P99:     {percentile(sorted_e2e, 0.99):>8.0f} ms")
    print(f"    Min:     {min(sorted_e2e):>8.0f} ms")
    print(f"    Max:     {max(sorted_e2e):>8.0f} ms")

    print(f"\n  📈 吞吐")
    print(f"    请求吞吐:    {len(success) / total_time_s:.2f} req/s")
    print(f"    输入吞吐:    {total_input / total_time_s:.0f} tok/s")
    print(f"    输出吞吐:    {total_output / total_time_s:.0f} tok/s")
    print(f"    总吞吐:      {(total_input + total_output) / total_time_s:.0f} tok/s")

    # ── 保存逐条结果到 JSONL ──
    per_request_file = args.output or "loogle_bench_result.jsonl"
    with open(per_request_file, "w", encoding="utf-8") as f:
        for r in success:
            f.write(json.dumps({
                "index": r.get("index", 0),
                "doc_id": r.get("doc_id", ""),
                "qa_idx": r.get("qa_idx", 0),
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "cached_tokens": r["cached_tokens"],
                "theoretical_cached": r.get("theoretical_cached", 0),
                "cache_hit_rate": (
                    r["cached_tokens"] / r["prompt_tokens"]
                    if r["prompt_tokens"] > 0 else 0
                ),
                "theoretical_cache_rate": (
                    r.get("theoretical_cached", 0) / r["prompt_tokens"]
                    if r["prompt_tokens"] > 0 else 0
                ),
                "ttft_ms": round(r["ttft_ms"], 2),
                "tpot_ms": round(r["tpot_ms"], 2),
                "e2e_ms": round(r["e2e_ms"], 2),
                "sent_ts": round(r.get("sent_ts", 0), 6),
                "done_ts": round(r.get("done_ts", 0), 6),
            }, ensure_ascii=False) + "\n")
    print(f"\n  💾 逐条结果: {per_request_file}")

    # ── 保存汇总统计到 JSON ──
    summary_file = args.output_summary or "loogle_bench_summary.json"
    summary = {
        "config": {
            "dataset_path": args.dataset_path,
            "model": args.model,
            "url": args.url,
            "shared_prefix": args.shared_prefix,
            "max_tokens": args.max_tokens,
            "flush_cache": not args.no_flush_cache,
            "mode": mode_str.lower(),
            "request_rate": getattr(args, "request_rate", None),
            "max_concurrency": getattr(args, "max_concurrency", None),
        },
        "summary": {
            "total_requests": len(results),
            "success": len(success),
            "failed": len(failed),
            "duration_s": round(total_time_s, 3),
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_cached_tokens": total_cached,
            "total_theoretical_cached_tokens": sum(r.get("theoretical_cached", 0) for r in success),
            "overall_cache_hit_rate": round(overall_cache_rate / 100, 4),
            "theoretical_max_cache_rate": round(
                sum(r.get("theoretical_cached", 0) for r in success) / total_input
                if total_input > 0 else 0, 4
            ),
            "actual_vs_theoretical": round(
                total_cached / sum(r.get("theoretical_cached", 0) for r in success)
                if sum(r.get("theoretical_cached", 0) for r in success) > 0 else 0, 4
            ),
            "per_request_cache_hit_mean": round(statistics.mean(per_req_rates), 4),
            "per_request_cache_hit_median": round(statistics.median(per_req_rates), 4),
            "throughput_req_s": round(len(success) / total_time_s, 2),
            "input_throughput_tok_s": round(total_input / total_time_s, 1),
            "output_throughput_tok_s": round(total_output / total_time_s, 1),
        },
        "ttft_ms": {
            "mean": round(statistics.mean(sorted_ttft), 1),
            "median": round(statistics.median(sorted_ttft), 1),
            "p90": round(percentile(sorted_ttft, 0.9), 1),
            "p99": round(percentile(sorted_ttft, 0.99), 1),
            "min": round(min(sorted_ttft), 1),
            "max": round(max(sorted_ttft), 1),
        },
        "tpot_ms": {
            "mean": round(statistics.mean(sorted_tpot), 1) if sorted_tpot else 0,
            "median": round(statistics.median(sorted_tpot), 1) if sorted_tpot else 0,
            "p90": round(percentile(sorted_tpot, 0.9), 1) if sorted_tpot else 0,
            "p99": round(percentile(sorted_tpot, 0.99), 1) if sorted_tpot else 0,
            "min": round(min(sorted_tpot), 1) if sorted_tpot else 0,
            "max": round(max(sorted_tpot), 1) if sorted_tpot else 0,
        },
        "e2e_ms": {
            "mean": round(statistics.mean(sorted_e2e), 1),
            "median": round(statistics.median(sorted_e2e), 1),
            "p90": round(percentile(sorted_e2e, 0.9), 1),
            "p99": round(percentile(sorted_e2e, 0.99), 1),
            "min": round(min(sorted_e2e), 1),
            "max": round(max(sorted_e2e), 1),
        },
    }
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  💾 汇总统计: {summary_file}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="LooGLE Benchmark — 测试 TTFT / TPOT / Cache 命中率 / 吞吐",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # Offline 模式: 顺序发送 (调试 / 验证)
  python test.py --dataset-path dataset/longdep_qa.jsonl --shared-prefix --num-requests 30

  # Online 模式: 8 QPS, Poisson 到达, 64 并发
  python test.py --dataset-path dataset/longdep_qa.jsonl --shared-prefix \\
      --num-requests 100 --request-rate 8 --max-concurrency 64

  # 不限速全并发 (request-rate=inf)
  python test.py --dataset-path dataset/longdep_qa.jsonl --shared-prefix \\
      --num-requests 100 --request-rate inf --max-concurrency 64
        """,
    )
    # 数据参数
    parser.add_argument(
        "--dataset-path", required=True,
        help="LooGLE JSONL 数据集路径",
    )
    parser.add_argument(
        "--num-requests", type=int, default=50,
        help="最多发送多少条请求 (默认: 50)",
    )
    parser.add_argument(
        "--max-qa-per-doc", type=int, default=5,
        help="每个文档最多取几个问题 (默认: 5)",
    )
    parser.add_argument(
        "--context-limit", type=int, default=0,
        help="截断 context 到指定字符数 (0=不截断)",
    )

    # 模型与后端参数
    parser.add_argument(
        "-m", "--model", default="default",
        help="模型名称 (默认: default)",
    )
    parser.add_argument(
        "--url", default=ROUTER_URL,
        help=f"Router/Server 地址 (默认: {ROUTER_URL})",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=256,
        help="最大生成 token 数 (默认: 256，模拟短输出)",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="采样温度 (默认: 0.0)",
    )
    parser.add_argument(
        "--timeout", type=int, default=300,
        help="单个请求超时秒数 (默认: 300)",
    )

    # Online 模式参数
    parser.add_argument(
        "--request-rate", type=float, default=None,
        help="Online 模式请求速率 QPS (Poisson 到达)。不设置则使用 Offline 顺序模式。"
             "设为 inf 表示无间隔全部并发。",
    )
    parser.add_argument(
        "--max-concurrency", type=int, default=32,
        help="最大并发数 (默认: 32，仅在 --request-rate 设置时生效)",
    )

    # 测试模式参数
    parser.add_argument(
        "--shared-prefix", action="store_true",
        help="启用 shared prefix 模式 (同文档问题共享 context → 高 cache 命中)",
    )
    parser.add_argument(
        "--no-flush-cache", action="store_true",
        help="测试前不清空 KV cache（默认会清空 prefill + decode 两侧缓存）",
    )
    parser.add_argument(
        "--prefill-url", type=str, default=PREFILL_URL,
        help=f"Prefill server 地址，用于 flush cache (默认: {PREFILL_URL})",
    )
    parser.add_argument(
        "--decode-url", type=str, default=DECODE_URL,
        help=f"Decode server 地址，用于 flush cache (默认: {DECODE_URL})",
    )
    parser.add_argument(
        "--delay", type=float, default=0.0,
        help="Offline 模式下请求间延迟秒数 (默认: 0)",
    )
    parser.add_argument(
        "--output", type=str, default="",
        help="逐条结果输出文件路径 (默认: loogle_bench_result.jsonl)",
    )
    parser.add_argument(
        "--output-summary", type=str, default="",
        help="汇总统计输出文件路径 (默认: loogle_bench_summary.json)",
    )

    parser.add_argument(
        "--disable-shuffle", action="store_true",
        help="禁用请求打散 (默认会 shuffle，与 SGLang bench 行为一致)",
    )

    # 理论分析参数
    parser.add_argument(
        "--tokenizer-path", type=str, default="Qwen/Qwen3-0.6B",
        help="Tokenizer 模型路径，用于理论 cache 命中率分析 "
             "(默认: Qwen/Qwen3-0.6B)",
    )
    parser.add_argument(
        "--no-theoretical", action="store_true",
        help="跳过理论 cache 命中率分析",
    )

    # 工具参数
    parser.add_argument(
        "--health", action="store_true",
        help="仅做健康检查后退出",
    )
    parser.add_argument(
        "--show-sample", action="store_true",
        help="打印样例 prompt 后退出 (用于验证数据加载)",
    )
    args = parser.parse_args()

    # ── 仅做数据校验（不需要服务在线）──
    if args.show_sample:
        if not os.path.exists(args.dataset_path):
            print(f"[ERROR] 数据集不存在: {args.dataset_path}")
            sys.exit(1)
        data = load_loogle(args.dataset_path)
        requests_list, doc_contexts = build_requests(
            data,
            shared_prefix=args.shared_prefix,
            max_qa_per_doc=args.max_qa_per_doc,
            num_requests=3,
            context_limit=args.context_limit,
            shuffle=not args.disable_shuffle,
        )
        if not requests_list:
            print("[ERROR] 未能构建任何请求")
            sys.exit(1)
        prompt, answer, doc_id, qa_idx = requests_list[0]
        print(f"\n{'='*60}")
        print(f"样例请求 (doc_id={doc_id}, qa_index={qa_idx})")
        print(f"{'='*60}")
        print(f"Prompt ({len(prompt)} 字符):")
        print(prompt[:2000])
        if len(prompt) > 2000:
            print(f"... (截断，共 {len(prompt)} 字符)")
        print(f"\n期望答案: {answer[:200]}")
        if len(requests_list) > 1:
            p2, a2, d2, q2 = requests_list[1]
            if d2 == doc_id:
                print(f"\n同 doc 的下一个问题 (qa_index={q2}):")
                print(f"  Question 最后 200 字符: ...{p2[-200:]}")
        return

    # ── 健康检查 ──
    if not health_check(args.url):
        print("[ERROR] 服务不可达，请先启动 SGLang Router/Server")
        sys.exit(1)

    if args.health:
        return

    # ── 加载数据 ──
    if not os.path.exists(args.dataset_path):
        print(f"[ERROR] 数据集不存在: {args.dataset_path}")
        print("请从 HuggingFace 下载 LooGLE:")
        print("  curl -L -o dataset/longdep_qa.jsonl \\")
        print("    https://huggingface.co/datasets/bigai-nlco/LooGLE/resolve/main/data/longdep_qa.jsonl")
        sys.exit(1)

    print(f"[Data] 加载 LooGLE: {args.dataset_path}")
    data = load_loogle(args.dataset_path)

    # ── 构建请求 ──
    requests_list, doc_contexts = build_requests(
        data,
        shared_prefix=args.shared_prefix,
        max_qa_per_doc=args.max_qa_per_doc,
        num_requests=args.num_requests,
        context_limit=args.context_limit,
        shuffle=not args.disable_shuffle,
    )
    if not requests_list:
        print("[ERROR] 未能构建任何请求")
        sys.exit(1)

    # ── 理论 Cache 命中率分析 ──
    theoretical_list: List[int] = []
    if not args.no_theoretical:
        tokenizer = None
        if HAS_TRANSFORMERS:
            try:
                print(f"[Tokenizer] 加载 {args.tokenizer_path} ...")
                tokenizer = AutoTokenizer.from_pretrained(
                    args.tokenizer_path, trust_remote_code=True
                )
                print(f"[Tokenizer] 加载成功")
            except Exception as e:
                print(f"[Tokenizer] 加载失败: {e}")
                print("[Tokenizer] 将跳过理论分析，仅进行实际测试")
        else:
            print("[Tokenizer] transformers 未安装，跳过理论分析")
            print("[Tokenizer] 安装: pip install transformers")

        if tokenizer is not None:
            theoretical_list = analyze_theoretical_cache(
                requests_list, doc_contexts, tokenizer
            )
    else:
        print("[理论分析] 已跳过 (--no-theoretical)")

    # ── 清空 Cache（默认总是清空 prefill + decode 两侧）──
    if not args.no_flush_cache:
        flush_cache(prefill_url=args.prefill_url, decode_url=args.decode_url)
        time.sleep(1.0)

    # ── 发送请求 ──
    t_bench_start = time.perf_counter()

    if args.request_rate is not None:
        # Online 并发模式
        results = run_online(requests_list, args, theoretical_list)
    else:
        # Offline 顺序模式
        results = run_offline(requests_list, args, theoretical_list)

    t_bench_end = time.perf_counter()
    total_time = t_bench_end - t_bench_start

    # ── 输出结果 ──
    print_results(results, total_time, args)


if __name__ == "__main__":
    main()
