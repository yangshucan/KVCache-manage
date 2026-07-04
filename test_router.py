#!/usr/bin/env python3
"""
向 SGLang Router 发送推理请求的测试脚本。
支持 OpenAI 兼容 API: /v1/chat/completions
"""

import argparse
import json
import time
import requests

# 默认地址与 start_router.sh 一致
ROUTER_URL = "http://localhost:8000"


def chat_completion(
    prompt: str,
    model: str = "default",
    max_tokens: int = 1024,
    stream: bool = True,
    temperature: float = 0.7,
    base_url: str = ROUTER_URL,
) -> None:
    """发送 /v1/chat/completions 请求"""
    url = f"{base_url}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }

    print(f"[请求] POST {url}")
    print(f"[Payload] {json.dumps(payload, ensure_ascii=False, indent=2)}")
    print("-" * 50)

    t_start = time.time()

    if stream:
        # 流式响应 — 逐字节读取避免 UTF-8 跨块截断
        with requests.post(url, json=payload, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            print("[流式输出]")
            buffer = ""
            in_think = False
            for chunk_bytes in resp.iter_content(chunk_size=None):
                # 以 UTF-8 安全方式追加到缓冲区
                buffer += chunk_bytes.decode("utf-8", errors="replace")
                # 按行解析 SSE
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line or line.startswith(":"):
                        continue
                    if line == "data: [DONE]":
                        break
                    if line.startswith("data: "):
                        try:
                            chunk = json.loads(line[6:])
                            delta = chunk.get("choices", [{}])[0].get("delta", {})
                            # Qwen3 思考模型：思考过程在 reasoning_content，正文在 content
                            reasoning = delta.get("reasoning_content", "") or ""
                            content = delta.get("content", "") or ""
                            if reasoning:
                                # 标记思考过程（灰色/折叠）
                                if not in_think:
                                    in_think = True
                                    print("\n--- 思考过程 ---")
                                print(reasoning, end="", flush=True)
                            if content:
                                if in_think:
                                    in_think = False
                                    print("\n--- 回复正文 ---")
                                print(content, end="", flush=True)
                        except json.JSONDecodeError:
                            pass
            print()  # 换行
    else:
        # 非流式响应
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        elapsed = time.time() - t_start
        print(f"[响应] 耗时 {elapsed:.2f}s")
        print(json.dumps(data, ensure_ascii=False, indent=2))

        # 提取回复内容
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        if content:
            print(f"\n[回复内容]\n{content}")


def list_models(base_url: str = ROUTER_URL) -> None:
    """查询可用模型列表"""
    url = f"{base_url}/v1/models"
    print(f"[请求] GET {url}")
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    print(json.dumps(data, ensure_ascii=False, indent=2))


def health_check(base_url: str = ROUTER_URL) -> None:
    """简单连通性检查"""
    url = f"{base_url}/health"
    try:
        resp = requests.get(url, timeout=5)
        print(f"[健康检查] {url} -> {resp.status_code} {resp.text}")
    except requests.ConnectionError:
        print(f"[健康检查] {url} -> 无法连接")


def main():
    parser = argparse.ArgumentParser(
        description="SGLang Router 推理测试脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 健康检查
  python test_router.py --health

  # 查询模型列表
  python test_router.py --models

  # 发送一次对话请求
  python test_router.py -p "用中文介绍你自己"

  # 指定模型和最大 token
  python test_router.py -p "写一首关于春天的诗" -m Qwen --max-tokens 512

  # 流式输出
  python test_router.py -p "讲个笑话" --stream

  # 自定义 Router 地址
  python test_router.py -p "Hello" --url http://192.168.1.100:8000
        """,
    )
    parser.add_argument("-p", "--prompt", default="你好啊", help="推理提示词")
    parser.add_argument("-m", "--model", default="default", help="模型名称")
    parser.add_argument("--max-tokens", type=int, default=4096, help="最大生成 token 数")
    parser.add_argument("--temperature", type=float, default=0.7, help="采样温度")
    parser.add_argument("--stream", action="store_true", help="启用流式输出")
    parser.add_argument("--url", default=ROUTER_URL, help=f"Router 地址 (默认: {ROUTER_URL})")
    parser.add_argument("--health", action="store_true", help="健康检查")
    parser.add_argument("--models", action="store_true", help="查询模型列表")
    args = parser.parse_args()

    if args.health:
        health_check(args.url)
        return

    if args.models:
        list_models(args.url)
        return

    # 先做健康检查
    health_check(args.url)

    # 发送推理请求
    chat_completion(
        prompt=args.prompt,
        model=args.model,
        max_tokens=args.max_tokens,
        stream=args.stream,
        temperature=args.temperature,
        base_url=args.url,
    )


if __name__ == "__main__":
    main()
