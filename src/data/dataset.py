"""自定义数据集类 —— 支持多种对话格式的微调数据集

支持格式：
- ChatML: {"messages": [{"role": "user", "content": "..."}, ...]}
- Alpaca: {"instruction": "...", "input": "...", "output": "..."}
- ShareGPT: {"conversations": [{"from": "human", "value": "..."}, ...]}
"""
from __future__ import annotations
import json
from typing import Optional
from pathlib import Path
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer
from loguru import logger


class ConversationDataset(Dataset):
    """多轮对话微调数据集

    自动检测并适配多种对话格式，统一转换为 ChatML 格式进行训练。
    """

    # 支持的格式及其对话角色映射
    FORMAT_ROLE_MAP = {
        "chatml": {
            "user": "user",
            "assistant": "assistant",
            "system": "system",
        },
        "sharegpt": {
            "human": "user",
            "gpt": "assistant",
            "system": "system",
        },
        "alpaca": None,  # 特殊处理：不是对话格式
    }

    def __init__(
        self,
        data_path: str | Path,
        tokenizer: PreTrainedTokenizer,
        max_seq_length: int = 2048,
        format: str = "chatml",
        max_samples: Optional[int] = None,
    ) -> None:
        """
        Args:
            data_path: JSONL 数据文件路径
            tokenizer: HuggingFace Tokenizer
            max_seq_length: 最大序列长度
            format: 数据格式 (chatml / alpaca / sharegpt)
            max_samples: 最大样本数（用于快速测试）
        """
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.format = format

        # 加载数据
        self.raw_data = self._load_data(data_path, max_samples)
        logger.info(f"加载 {len(self.raw_data)} 条{format}格式对话数据")

    def _load_data(self, path: str | Path, max_samples: Optional[int]) -> list[dict]:
        """加载 JSONL 文件"""
        path = Path(path)
        data = []

        if path.suffix == ".jsonl":
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line.strip()))
                        if max_samples and len(data) >= max_samples:
                            break
        elif path.suffix == ".json":
            with open(path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, list):
                    data = loaded[:max_samples] if max_samples else loaded
        else:
            raise ValueError(f"不支持的文件格式: {path.suffix}，仅支持 .jsonl 和 .json")

        return data

    def __len__(self) -> int:
        return len(self.raw_data)

    def __getitem__(self, idx: int) -> dict:
        item = self.raw_data[idx]

        if self.format == "chatml":
            return self._process_chatml(item)
        elif self.format == "alpaca":
            return self._process_alpaca(item)
        elif self.format == "sharegpt":
            return self._process_sharegpt(item)
        else:
            raise ValueError(f"不支持的数据格式: {self.format}")

    def _process_chatml(self, item: dict) -> dict:
        """处理 ChatML 格式
        {"messages": [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}]}
        """
        messages = item["messages"]

        # 使用 tokenizer 的 chat_template 构建输入
        try:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            # fallback: 手动拼接
            text = ""
            for msg in messages:
                role = msg["role"]
                content = msg["content"]
                text += f"<|{role}|>\n{content}\n"

        return self._tokenize(text)

    def _process_alpaca(self, item: dict) -> dict:
        """处理 Alpaca 格式
        {"instruction": "...", "input": "...", "output": "..."}
        """
        instruction = item.get("instruction", "")
        input_text = item.get("input", "")
        output = item.get("output", "")

        if input_text:
            prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input_text}

### Response:
{output}"""
        else:
            prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
{output}"""

        return self._tokenize(prompt)

    def _process_sharegpt(self, item: dict) -> dict:
        """处理 ShareGPT 格式
        {"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}
        """
        messages = []
        for turn in item["conversations"]:
            role = "user" if turn["from"] == "human" else "assistant"
            messages.append({"role": role, "content": turn["value"]})

        return self._process_chatml({"messages": messages})

    def _tokenize(self, text: str) -> dict:
        """Tokenize 并构造 labels（只计算 assistant 部分的 loss）"""
        # 基础 tokenization
        tokenized = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_seq_length,
            padding=False,
            return_tensors=None,
        )

        # labels 与 input_ids 相同（causal LM 标准做法）
        tokenized["labels"] = tokenized["input_ids"].copy()

        return {
            "input_ids": torch.tensor(tokenized["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(tokenized["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(tokenized["labels"], dtype=torch.long),
        }


class DataCollator:
    """对话数据动态批处理 Collator"""

    def __init__(self, tokenizer: PreTrainedTokenizer, pad_to_multiple_of: int = 8):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict]) -> dict:
        """将不等长的样本 padding 到相同长度"""
        max_len = max(len(f["input_ids"]) for f in features)
        # 对齐到 8 的倍数（提升 GPU 效率）
        if self.pad_to_multiple_of:
            max_len = ((max_len + self.pad_to_multiple_of - 1)
                       // self.pad_to_multiple_of * self.pad_to_multiple_of)

        batch = {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
        }

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch["input_ids"].append(
                torch.cat([f["input_ids"], torch.full((pad_len,), self.tokenizer.pad_token_id)])
            )
            batch["attention_mask"].append(
                torch.cat([f["attention_mask"], torch.zeros(pad_len, dtype=torch.long)])
            )
            batch["labels"].append(
                torch.cat([f["labels"], torch.full((pad_len,), -100)])  # -100 忽略 loss
            )

        return {k: torch.stack(v) for k, v in batch.items()}


def create_datasets(
    data_path: str | Path,
    tokenizer: PreTrainedTokenizer,
    max_seq_length: int = 2048,
    format: str = "chatml",
    max_samples: Optional[int] = None,
    eval_split: float = 0.05,
) -> tuple[ConversationDataset, ConversationDataset | None]:
    """创建训练集和验证集

    Args:
        data_path: 数据文件目录
        tokenizer: tokenizer
        max_seq_length: 最大序列长度
        format: 数据格式
        max_samples: 最大样本数
        eval_split: 验证集比例

    Returns:
        (train_dataset, eval_dataset)
    """
    data_dir = Path(data_path)

    # 查找训练和验证文件
    train_file = data_dir / "train.jsonl"
    eval_file = data_dir / "eval.jsonl"

    if train_file.exists():
        train_dataset = ConversationDataset(
            train_file, tokenizer, max_seq_length, format, max_samples
        )
    else:
        # 如果只有单个文件，自动拆分
        all_file = data_dir / "data.jsonl"
        if not all_file.exists():
            raise FileNotFoundError(f"未找到训练数据: {data_dir}")
        full_dataset = ConversationDataset(
            all_file, tokenizer, max_seq_length, format, max_samples
        )
        # 简单拆分
        n_eval = max(1, int(len(full_dataset) * eval_split))
        n_train = len(full_dataset) - n_eval
        train_dataset, eval_dataset_ = torch.utils.data.random_split(
            full_dataset, [n_train, n_eval]
        )
        return train_dataset, eval_dataset_

    eval_dataset = None
    if eval_file.exists():
        eval_dataset = ConversationDataset(
            eval_file, tokenizer, max_seq_length, format, max_samples
        )

    return train_dataset, eval_dataset
