"""数据集模块测试"""
import pytest
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch
import torch
from src.data.dataset import ConversationDataset, DataCollator


@pytest.fixture
def mock_tokenizer():
    """创建模拟 Tokenizer"""
    tokenizer = Mock()
    tokenizer.pad_token = "<pad>"
    tokenizer.eos_token = "</s>"
    tokenizer.pad_token_id = 0
    tokenizer.eos_token_id = 1

    def apply_chat_template(messages, tokenize=True, **kwargs):
        text = ""
        for msg in messages:
            text += f"<|{msg['role']}|>\n{msg['content']}\n"
        if tokenize:
            return [2, 3, 4, 5]  # dummy token ids
        return text

    tokenizer.apply_chat_template = apply_chat_template

    def tokenize_impl(text, **kwargs):
        # 返回简单模拟结果
        tokens = list(range(min(len(text) // 10, 100)))
        return {
            "input_ids": tokens,
            "attention_mask": [1] * len(tokens),
        }

    tokenizer.side_effect = tokenize_impl  # 直接调用时使用
    tokenizer.__call__ = tokenize_impl

    return tokenizer


@pytest.fixture
def sample_chatml_data():
    """创建示例 ChatML 数据"""
    data = [
        {"messages": [
            {"role": "user", "content": "Python工程师需要什么技能？"},
            {"role": "assistant", "content": "Python工程师需要掌握..."},
        ]},
        {"messages": [
            {"role": "user", "content": "如何学习LangChain？"},
            {"role": "assistant", "content": "学习LangChain可以..."},
        ]},
    ]
    return data


class TestConversationDataset:
    """数据集测试"""

    def test_chatml_loading(self, mock_tokenizer, sample_chatml_data):
        """测试 ChatML 格式加载"""
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = Path(tmpdir) / "train.jsonl"
            with open(data_path, "w", encoding="utf-8") as f:
                for item in sample_chatml_data:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")

            with patch.object(mock_tokenizer, '__call__', return_value={
                "input_ids": [1, 2, 3, 4, 5],
                "attention_mask": [1, 1, 1, 1, 1],
            }):
                dataset = ConversationDataset(
                    data_path=data_path,
                    tokenizer=mock_tokenizer,
                    max_seq_length=512,
                    format="chatml",
                )

                assert len(dataset) == 2
                sample = dataset[0]
                assert "input_ids" in sample
                assert "labels" in sample
                assert "attention_mask" in sample

    def test_alpaca_loading(self, mock_tokenizer):
        """测试 Alpaca 格式加载"""
        data = [
            {"instruction": "写一个排序函数", "input": "", "output": "def sort(arr): return sorted(arr)"},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = Path(tmpdir) / "train.jsonl"
            with open(data_path, "w", encoding="utf-8") as f:
                for item in data:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")

            with patch.object(mock_tokenizer, '__call__', return_value={
                "input_ids": [1, 2, 3],
                "attention_mask": [1, 1, 1],
            }):
                dataset = ConversationDataset(
                    data_path=data_path,
                    tokenizer=mock_tokenizer,
                    format="alpaca",
                )
                assert len(dataset) == 1

    def test_max_samples_limiting(self, mock_tokenizer, sample_chatml_data):
        """测试 max_samples 限制"""
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = Path(tmpdir) / "train.jsonl"
            with open(data_path, "w", encoding="utf-8") as f:
                for item in sample_chatml_data * 5:  # 10条
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")

            with patch.object(mock_tokenizer, '__call__', return_value={
                "input_ids": [1, 2, 3],
                "attention_mask": [1, 1, 1],
            }):
                dataset = ConversationDataset(
                    data_path=data_path,
                    tokenizer=mock_tokenizer,
                    max_samples=3,
                    format="chatml",
                )
                assert len(dataset) == 3


class TestDataCollator:
    """Data Collator 测试"""

    def test_padding(self):
        """测试 padding 功能"""
        tokenizer = Mock()
        tokenizer.pad_token_id = 0
        collator = DataCollator(tokenizer, pad_to_multiple_of=None)

        features = [
            {"input_ids": torch.tensor([1, 2, 3]), "attention_mask": torch.tensor([1, 1, 1]), "labels": torch.tensor([1, 2, 3])},
            {"input_ids": torch.tensor([4, 5]), "attention_mask": torch.tensor([1, 1]), "labels": torch.tensor([4, 5])},
        ]

        batch = collator(features)

        assert batch["input_ids"].shape == (2, 3)  # padded to max_len=3
        assert batch["input_ids"][1][2] == 0  # 填充 token
        assert batch["labels"][1][2] == -100  # 忽略 loss
