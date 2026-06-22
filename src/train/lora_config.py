"""LoRA/QLoRA 配置管理 —— 集中管理 PEFT 配置的创建逻辑"""
from __future__ import annotations
import torch
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)
from transformers import PreTrainedModel, BitsAndBytesConfig
from loguru import logger


def create_lora_config(config: dict) -> LoraConfig:
    """从配置字典创建 LoRA 配置

    Args:
        config: 完整的训练配置字典

    Returns:
        LoraConfig 对象
    """
    lora_cfg = config.get("lora", {})

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("alpha", 32),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        target_modules=lora_cfg.get("target_modules", [
            "q_proj", "v_proj", "k_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]),
        modules_to_save=lora_cfg.get("modules_to_save", ["lm_head", "embed_tokens"]),
        bias="none",
    )


def create_bnb_config(config: dict) -> BitsAndBytesConfig | None:
    """创建 4-bit 量化配置（用于 QLoRA）

    Args:
        config: 完整的训练配置字典

    Returns:
        BitsAndBytesConfig 或 None（未启用 QLoRA）
    """
    qlora_cfg = config.get("qlora", {})
    if not qlora_cfg.get("enabled", False):
        return None

    quant_type = qlora_cfg.get("quant_type", "nf4")
    compute_dtype = torch.bfloat16 if config.get("training", {}).get("bf16") else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=qlora_cfg.get("double_quant", True),
    )

    logger.info(f"QLoRA 量化配置: 4-bit {quant_type}, double_quant={bnb_config.bnb_4bit_use_double_quant}")
    return bnb_config


def apply_lora(model: PreTrainedModel, config: dict) -> PeftModel:
    """将 LoRA 适配器应用到模型

    自动处理 QLoRA 的 k-bit 训练准备。

    Args:
        model: 基座模型
        config: 完整配置字典

    Returns:
        包装了 LoRA 适配器的 PeftModel
    """
    lora_cfg = config.get("lora", {})
    qlora_cfg = config.get("qlora", {})

    if not lora_cfg.get("enabled", True):
        logger.info("LoRA 未启用，使用全参数训练")
        return model

    # QLoRA 需要先准备 k-bit 训练
    if qlora_cfg.get("enabled", False):
        logger.info("准备 4-bit 量化训练...")
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.get("training", {}).get("gradient_checkpointing", False),
        )

    # 创建并应用 LoRA
    peft_config = create_lora_config(config)
    model = get_peft_model(model, peft_config)

    # 打印可训练参数量
    trainable_params, total_params = model.get_nb_trainable_parameters()
    logger.info(
        f"LoRA 可训练参数: {trainable_params:,} / {total_params:,} "
        f"({100 * trainable_params / total_params:.2f}%)"
    )

    return model


def load_adapter(base_model: PreTrainedModel, adapter_path: str) -> PeftModel:
    """从保存的适配器加载 LoRA 模型

    Args:
        base_model: 基座模型
        adapter_path: 适配器权重路径

    Returns:
        PeftModel
    """
    model = PeftModel.from_pretrained(base_model, adapter_path)
    logger.info(f"LoRA 适配器已加载: {adapter_path}")
    return model


def merge_and_save(
    base_model: PreTrainedModel,
    adapter_path: str,
    output_path: str,
) -> None:
    """合并 LoRA 权重到基座模型并保存

    合并后的模型可直接用于推理或继续训练，不再依赖 PEFT。

    Args:
        base_model: 基座模型
        adapter_path: LoRA 适配器路径
        output_path: 合并模型保存路径
    """
    logger.info(f"加载适配器: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)

    logger.info("合并 LoRA 权重...")
    merged_model = model.merge_and_unload()

    logger.info(f"保存合并模型到: {output_path}")
    merged_model.save_pretrained(output_path)

    # 同时复制 tokenizer
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        tokenizer.save_pretrained(output_path)
    except Exception:
        logger.warning("Tokenizer 保存失败，请手动复制")
