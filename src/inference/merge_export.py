"""模型合并导出 —— 将 LoRA 适配器合并到基座模型并导出

Usage:
    python -m src.inference.merge_export \
        --base_model meta-llama/Meta-Llama-3-8B \
        --adapter_path ./output/llama3-lora \
        --output_path ./output/merged
"""
from __future__ import annotations
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from loguru import logger
from src.train.lora_config import merge_and_save


def merge_and_export(
    base_model_name: str,
    adapter_path: str,
    output_path: str,
    push_to_hub: bool = False,
    hub_repo_name: str | None = None,
) -> None:
    """合并 LoRA 权重并导出完整模型

    Args:
        base_model_name: 基座模型名称
        adapter_path: LoRA 适配器路径
        output_path: 输出路径
        push_to_hub: 是否推送到 HuggingFace Hub
        hub_repo_name: Hub 仓库名称
    """
    logger.info(f"加载基座模型: {base_model_name}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="cpu",  # 在 CPU 上合并（避免 GPU OOM）
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        adapter_path,
        trust_remote_code=True,
    )

    merge_and_save(base_model, adapter_path, output_path)

    # 验证合并后的模型
    logger.info("验证合并后的模型...")
    merged_model = AutoModelForCausalLM.from_pretrained(
        output_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    logger.info(f"合并模型加载成功: {type(merged_model).__name__}")

    # 简单推理测试
    test_prompt = "你好，请介绍一下你自己。"
    logger.info(f"推理测试: '{test_prompt}'")
    inputs = tokenizer(test_prompt, return_tensors="pt").to(merged_model.device)
    with torch.no_grad():
        outputs = merged_model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.7,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    logger.info(f"模型回复: {response[len(test_prompt):][:200]}")

    # 推送到 HuggingFace Hub
    if push_to_hub and hub_repo_name:
        logger.info(f"推送到 HuggingFace Hub: {hub_repo_name}")
        merged_model.push_to_hub(hub_repo_name)
        tokenizer.push_to_hub(hub_repo_name)
        logger.info("推送完成")

    logger.info(f"✅ 模型合并完成: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="合并 LoRA 权重到基座模型")
    parser.add_argument("--base_model", type=str, required=True, help="基座模型名称或路径")
    parser.add_argument("--adapter_path", type=str, required=True, help="LoRA 适配器路径")
    parser.add_argument("--output_path", type=str, required=True, help="合并模型保存路径")
    parser.add_argument("--push_to_hub", action="store_true", help="推送到 HuggingFace Hub")
    parser.add_argument("--hub_repo_name", type=str, default=None, help="Hub 仓库名称")

    args = parser.parse_args()
    merge_and_export(
        base_model_name=args.base_model,
        adapter_path=args.adapter_path,
        output_path=args.output_path,
        push_to_hub=args.push_to_hub,
        hub_repo_name=args.hub_repo_name,
    )


if __name__ == "__main__":
    main()
