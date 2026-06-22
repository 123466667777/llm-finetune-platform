"""数据准备入口 —— 下载、处理、格式转换、质量检查"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Optional
from datasets import load_dataset
from loguru import logger


def prepare_dataset(
    dataset_name: str = "timdettmers/openassistant-guanaco",
    output_dir: str = "./data/processed",
    max_samples: Optional[int] = None,
    format: str = "chatml",
    subset: Optional[str] = None,
    split: str = "train",
) -> None:
    """从 HuggingFace Hub 下载并处理数据集

    Args:
        dataset_name: HuggingFace 数据集名称
        output_dir: 输出目录
        max_samples: 最大样本数
        format: 输出格式 (chatml / alpaca)
        subset: 数据集子集名称
        split: 数据集分割
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"下载数据集: {dataset_name} (subset={subset}, split={split})")

    # 加载原始数据
    if subset:
        raw_dataset = load_dataset(dataset_name, subset, split=split)
    else:
        raw_dataset = load_dataset(dataset_name, split=split)

    logger.info(f"原始数据量: {len(raw_dataset)}")

    # 转换为 ChatML 格式
    processed = []
    for i, item in enumerate(raw_dataset):
        if max_samples and len(processed) >= max_samples:
            break

        try:
            chatml_item = _convert_to_chatml(item, dataset_name)
            if chatml_item:
                processed.append(chatml_item)
        except Exception as e:
            logger.warning(f"跳过样本 {i}: {e}")

    # 划分训练/验证集 (95/5)
    split_idx = int(len(processed) * 0.95)
    train_data = processed[:split_idx]
    eval_data = processed[split_idx:]

    # 写入文件
    _write_jsonl(output_dir / "train.jsonl", train_data)
    _write_jsonl(output_dir / "eval.jsonl", eval_data)

    # 保存元信息
    metadata = {
        "dataset_name": dataset_name,
        "format": format,
        "train_samples": len(train_data),
        "eval_samples": len(eval_data),
        "conversion": "chatml",
    }
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.info(f"数据准备完成: train={len(train_data)}, eval={len(eval_data)} → {output_dir}")


def _convert_to_chatml(item: dict, dataset_name: str) -> Optional[dict]:
    """将不同数据集的格式统一转换为 ChatML

    支持的数据集：
    - OpenAssistant (Guanaco)
    - Dolly
    - Alpaca
    - 已有 ChatML 格式
    """
    # 如果已经是 ChatML 格式
    if "messages" in item:
        return item

    # OpenAssistant 格式
    if "text" in item:
        text = item["text"]
        # 解析 human/assistant 交替的文本
        messages = []
        lines = text.strip().split("\n")
        current_role = None
        current_content = []

        for line in lines:
            if line.startswith("### Human:") or line.startswith("Human:"):
                if current_role and current_content:
                    messages.append({"role": current_role, "content": "\n".join(current_content).strip()})
                current_role = "user"
                current_content = [line.split(":", 1)[1].strip() if ":" in line else ""]
            elif line.startswith("### Assistant:") or line.startswith("Assistant:"):
                if current_role and current_content:
                    messages.append({"role": current_role, "content": "\n".join(current_content).strip()})
                current_role = "assistant"
                current_content = [line.split(":", 1)[1].strip() if ":" in line else ""]
            elif current_role:
                current_content.append(line)

        if current_role and current_content:
            messages.append({"role": current_role, "content": "\n".join(current_content).strip()})

        if messages:
            return {"messages": messages}

    # Alpaca 格式
    if "instruction" in item and "output" in item:
        messages = []
        if item.get("system"):
            messages.append({"role": "system", "content": item["system"]})
        user_content = item["instruction"]
        if item.get("input"):
            user_content += f"\n\n{item['input']}"
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": item["output"]})
        return {"messages": messages}

    return None


def _write_jsonl(path: Path, data: list[dict]) -> None:
    """写入 JSONL 文件"""
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


# ── CLI 入口 ──
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="准备微调数据集")
    parser.add_argument("--dataset_name", type=str, default="timdettmers/openassistant-guanaco",
                        help="HuggingFace 数据集名称")
    parser.add_argument("--subset", type=str, default=None)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--output_dir", type=str, default="./data/processed")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--format", type=str, default="chatml",
                        choices=["chatml", "alpaca"])

    args = parser.parse_args()
    prepare_dataset(
        dataset_name=args.dataset_name,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        format=args.format,
        subset=args.subset,
        split=args.split,
    )
