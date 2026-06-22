"""vLLM 推理服务 —— 高性能模型推理部署

基于 vLLM 的 OpenAI 兼容 API 服务，支持：
- PagedAttention 高效 KV 缓存管理
- 连续批处理 (Continuous Batching)
- OpenAI 兼容的 /v1/chat/completions 接口
- 流式输出 (SSE)
- 多 GPU 张量并行

Usage:
    python -m src.inference.serve --model_path ./output/merged --port 8080
"""
from __future__ import annotations
import argparse
import subprocess
import sys
import json
from pathlib import Path
from typing import Optional
from loguru import logger


def start_vllm_server(
    model_path: str,
    host: str = "0.0.0.0",
    port: int = 8080,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.90,
    max_model_len: Optional[int] = None,
    dtype: str = "auto",
    enforce_eager: bool = False,
    enable_prefix_caching: bool = True,
    max_num_seqs: int = 256,
) -> None:
    """启动 vLLM OpenAI 兼容推理服务

    Args:
        model_path: 模型权重路径
        host: 监听地址
        port: 监听端口
        tensor_parallel_size: 张量并行 GPU 数
        gpu_memory_utilization: GPU 显存利用率 (0-1)
        max_model_len: 最大模型上下文长度
        dtype: 推理数据类型
        enforce_eager: 禁用 CUDA Graph（调试用）
        enable_prefix_caching: 启用前缀缓存
        max_num_seqs: 最大并发序列数
    """
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--host", host,
        "--port", str(port),
        "--tensor-parallel-size", str(tensor_parallel_size),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--dtype", dtype,
        "--max-num-seqs", str(max_num_seqs),
    ]

    if max_model_len:
        cmd.extend(["--max-model-len", str(max_model_len)])
    if enforce_eager:
        cmd.append("--enforce-eager")
    if enable_prefix_caching:
        cmd.append("--enable-prefix-caching")

    logger.info("=" * 60)
    logger.info("🚀 启动 vLLM 推理服务")
    logger.info(f"   模型: {model_path}")
    logger.info(f"   地址: http://{host}:{port}")
    logger.info(f"   API文档: http://{host}:{port}/docs")
    logger.info(f"   TP Size: {tensor_parallel_size}")
    logger.info(f"   GPU显存利用率: {gpu_memory_utilization}")
    logger.info("=" * 60)

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        logger.info("vLLM 服务已停止")
    except subprocess.CalledProcessError as e:
        logger.error(f"vLLM 启动失败: {e}")
        logger.info("尝试直接启动（降级方案）：使用 Transformers API 服务")

        # 降级方案：使用 FastAPI + Transformers 的简易推理服务
        _start_fallback_server(model_path, host, port)


def _start_fallback_server(model_path: str, host: str, port: int):
    """降级推理服务 —— 当 vLLM 不可用时，使用 Transformers + FastAPI"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from fastapi import FastAPI
    from pydantic import BaseModel
    import uvicorn

    logger.warning("使用降级推理方案（Transformers，性能较低）")

    # 加载模型
    logger.info(f"加载模型: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    app = FastAPI(title="LLM Inference API (Fallback)", version="1.0.0")

    class ChatRequest(BaseModel):
        messages: list[dict]
        max_tokens: int = 512
        temperature: float = 0.7
        stream: bool = False

    @app.post("/v1/chat/completions")
    @app.get("/health")
    async def health():
        return {"status": "ok", "model": model_path}

    @app.post("/v1/chat/completions")
    async def chat(request: ChatRequest):
        # 构建 prompt
        text = tokenizer.apply_chat_template(
            request.messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature if request.temperature > 0 else 1.0,
                do_sample=request.temperature > 0,
                pad_token_id=tokenizer.eos_token_id,
            )

        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        return {
            "id": "chatcmpl-fallback",
            "object": "chat.completion",
            "created": 0,
            "model": model_path,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": response},
                "finish_reason": "stop",
            }],
        }

    logger.info(f"启动降级服务: http://{host}:{port}")
    logger.info(f"API文档: http://{host}:{port}/docs")

    uvicorn.run(app, host=host, port=port, log_level="info")


# ── CLI ──
def main():
    parser = argparse.ArgumentParser(description="启动模型推理服务")
    parser.add_argument("--model_path", type=str, required=True, help="模型路径")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--tensor_parallel_size", type=int, default=1,
                        help="张量并行 GPU 数量")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    parser.add_argument("--max_model_len", type=int, default=None)
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--enforce_eager", action="store_true",
                        help="禁用 CUDA Graph（调试用）")
    parser.add_argument("--no_prefix_caching", action="store_true",
                        help="禁用前缀缓存")

    args = parser.parse_args()
    start_vllm_server(
        model_path=args.model_path,
        host=args.host,
        port=args.port,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        dtype=args.dtype,
        enforce_eager=args.enforce_eager,
        enable_prefix_caching=not args.no_prefix_caching,
    )


if __name__ == "__main__":
    main()
