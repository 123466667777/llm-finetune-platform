"""训练入口 —— 统一的模型微调启动脚本

支持：
- SFT 全参数微调
- LoRA 高效微调
- QLoRA 4-bit 量化微调
- DPO 偏好对齐训练
- DeepSpeed 分布式训练

Usage:
    python -m src.train.run --config configs/llama3_8b_lora.yaml
    python -m src.train.run --config configs/qwen2_7b_qlora.yaml --max_samples 100
    torchrun --nproc_per_node=4 -m src.train.run --config configs/llama3_8b_lora.yaml
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from loguru import logger
from src.utils.config import load_config, merge_configs
from src.train.lora_config import create_bnb_config, apply_lora
from src.data.dataset import create_datasets, DataCollator


def setup_logging(log_dir: str = "./output/logs") -> None:
    """配置日志"""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger.add(
        Path(log_dir) / "train_{time}.log",
        rotation="100 MB",
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    )


def run_training(config: dict) -> None:
    """执行训练主流程

    Args:
        config: 完整训练配置字典
    """
    # ── 1. 配置解析 ──
    model_cfg = config["model"]
    train_cfg = config["training"]
    data_cfg = config["dataset"]
    lora_cfg = config.get("lora", {})
    dpo_cfg = config.get("dpo", {})
    track_cfg = config.get("tracking", {})

    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(str(output_dir / "logs"))

    # ── 2. 日志环境信息 ──
    logger.info("=" * 60)
    logger.info(f"🚀 启动训练: {model_cfg['name']}")
    logger.info(f"   输出目录: {output_dir}")
    logger.info(f"   LoRA: {lora_cfg.get('enabled', True)}")
    logger.info(f"   QLoRA: {config.get('qlora', {}).get('enabled', False)}")
    logger.info(f"   DPO: {dpo_cfg.get('enabled', False)}")
    logger.info(f"   GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    logger.info(f"   CUDA: {torch.version.cuda}")
    logger.info(f"   PyTorch: {torch.__version__}")
    logger.info(f"   Transformers: {transformers.__version__}")
    logger.info("=" * 60)

    # ── 3. 加载 Tokenizer ──
    logger.info("加载 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["name"],
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )

    # 设置 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        logger.info("pad_token 设置为 eos_token")

    # ── 4. 加载模型 ──
    logger.info(f"加载模型: {model_cfg['name']}")
    model_kwargs = {
        "trust_remote_code": model_cfg.get("trust_remote_code", False),
        "torch_dtype": getattr(torch, model_cfg.get("torch_dtype", "bfloat16")),
    }

    if model_cfg.get("use_flash_attention", False):
        model_kwargs["attn_implementation"] = "flash_attention_2"
        logger.info("启用 Flash Attention 2")

    # QLoRA 量化配置
    bnb_config = create_bnb_config(config)
    if bnb_config:
        model_kwargs["quantization_config"] = bnb_config

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        **model_kwargs,
    )

    # 启用梯度检查点（节省显存）
    if train_cfg.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
        # 与 gradient_checkpointing 兼容的必要设置
        model.config.use_cache = False
        logger.info("梯度检查点已启用")

    # ── 5. 应用 LoRA ──
    if lora_cfg.get("enabled", True):
        model = apply_lora(model, config)

    # ── 6. 准备数据 ──
    logger.info(f"加载数据: {data_cfg['train_file']}")
    train_dataset, eval_dataset = create_datasets(
        data_path=str(Path(data_cfg["train_file"]).parent),
        tokenizer=tokenizer,
        max_seq_length=train_cfg.get("max_seq_length", 2048),
        format=data_cfg.get("format", "chatml"),
        max_samples=data_cfg.get("max_samples"),
    )

    data_collator = DataCollator(tokenizer)

    # ── 7. 训练参数 ──
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=train_cfg.get("num_epochs", 3),
        per_device_train_batch_size=train_cfg.get("per_device_batch_size", 4),
        per_device_eval_batch_size=train_cfg.get("per_device_batch_size", 4) * 2,
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 4),
        learning_rate=train_cfg.get("learning_rate", 2e-4),
        weight_decay=train_cfg.get("weight_decay", 0.01),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.03),
        warmup_steps=train_cfg.get("warmup_steps"),
        max_steps=train_cfg.get("max_steps", -1),
        lr_scheduler_type="cosine",
        logging_steps=train_cfg.get("logging_steps", 10),
        save_steps=train_cfg.get("save_steps", 500),
        save_total_limit=train_cfg.get("save_total_limit", 3),
        eval_steps=train_cfg.get("eval_steps", 500),
        evaluation_strategy="steps" if eval_dataset else "no",
        save_strategy="steps",
        load_best_model_at_end=True if eval_dataset else False,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=train_cfg.get("bf16", False),
        fp16=train_cfg.get("fp16", False),
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", False),
        ddp_find_unused_parameters=train_cfg.get("ddp_find_unused_parameters", False),
        dataloader_num_workers=train_cfg.get("dataloader_num_workers", 4),
        remove_unused_columns=train_cfg.get("remove_unused_columns", False),
        deepspeed=train_cfg.get("deepspeed"),
        report_to=_get_report_to(track_cfg),
        run_name=f"{model_cfg['name'].split('/')[-1]}-lora",
    )

    # ── 8. 创建 Trainer ──
    if dpo_cfg.get("enabled", False):
        from trl import DPOTrainer
        trainer = DPOTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            beta=dpo_cfg.get("beta", 0.1),
            max_prompt_length=dpo_cfg.get("max_prompt_length", 512),
            max_length=dpo_cfg.get("max_length", 1024),
        )
        logger.info("使用 DPO Trainer")
    else:
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=tokenizer,
            callbacks=[
                EarlyStoppingCallback(early_stopping_patience=3),
            ] if eval_dataset else None,
        )

    # ── 9. 开始训练 ──
    logger.info("🏋️ 开始训练...")
    trainer.train()

    # ── 10. 保存模型 ──
    logger.info(f"保存模型到: {output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(str(output_dir))

    # 保存训练配置
    import json
    with open(output_dir / "training_config.json", "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False, default=str)

    logger.info(f"✅ 训练完成！模型保存在: {output_dir}")
    logger.info(f"   下一步: python -m src.evaluate.eval --model_path {output_dir}")


def _get_report_to(track_cfg: dict) -> list[str]:
    """解析实验追踪后端"""
    reporters = []
    if track_cfg.get("mlflow", {}).get("enabled", False):
        reporters.append("mlflow")
    if track_cfg.get("wandb", {}).get("enabled", False):
        reporters.append("wandb")
    return reporters if reporters else ["none"]


# ── CLI ──
def main():
    parser = argparse.ArgumentParser(description="LLM 微调训练")
    parser.add_argument("--config", type=str, required=True, help="训练配置文件路径")
    parser.add_argument("--max_samples", type=int, default=None, help="覆盖配置中的 max_samples")
    parser.add_argument("--output_dir", type=str, default=None, help="覆盖输出目录")
    parser.add_argument("--local_rank", type=int, default=None, help="分布式训练的 local rank")

    args = parser.parse_args()

    config = load_config(args.config)

    # CLI 参数覆盖
    if args.max_samples:
        config["dataset"]["max_samples"] = args.max_samples
    if args.output_dir:
        config["training"]["output_dir"] = args.output_dir

    run_training(config)


if __name__ == "__main__":
    main()
